#!/usr/bin/env bash
set -euo pipefail
umask 077

# Ensure common Homebrew and user local bin paths are available when launched via Finder .command
for _dir in /opt/homebrew/bin /opt/homebrew/sbin /usr/local/bin /usr/local/sbin "$HOME/.local/bin"; do
  if [[ -d "$_dir" && ":$PATH:" != *":$_dir:"* ]]; then
    PATH="${PATH:+$PATH:}$_dir"
  fi
done
export PATH

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PORT="${TINGBIAO_PORT:-18761}"
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "错误：无效端口 TINGBIAO_PORT=${PORT}（需为 1-65535 的整数）。" >&2
  exit 1
fi

STOP_TIMEOUT_SEC="${TINGBIAO_STOP_TIMEOUT_SEC:-15}"
if ! [[ "$STOP_TIMEOUT_SEC" =~ ^[0-9]+$ ]] || (( STOP_TIMEOUT_SEC < 1 )); then
  STOP_TIMEOUT_SEC=15
fi

DATA_DIR_RAW="${TINGBIAO_DATA_DIR:-$ROOT_DIR/data}"
if [[ -d "$DATA_DIR_RAW" ]]; then
  DATA_DIR="$(cd "$DATA_DIR_RAW" && pwd -P)"
else
  DATA_DIR="$DATA_DIR_RAW"
fi

RUNTIME_DIR_RAW="${TINGBIAO_RUNTIME_DIR:-$DATA_DIR/.runtime}"
if [[ -d "$RUNTIME_DIR_RAW" ]]; then
  RUNTIME_DIR="$(cd "$RUNTIME_DIR_RAW" && pwd -P)"
else
  RUNTIME_DIR="$RUNTIME_DIR_RAW"
fi

PID_FILE="$RUNTIME_DIR/tingbiao_${PORT}.pid"
META_FILE="$RUNTIME_DIR/instance.json"
LOG_FILE="$RUNTIME_DIR/server_${PORT}.log"
URL="http://127.0.0.1:${PORT}"

pick_python() {
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    printf '%s\n' "$ROOT_DIR/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    command -v python3
  else
    printf '%s\n' ""
  fi
}

PY_BIN="$(pick_python)"
if [[ -z "$PY_BIN" ]]; then
  echo "错误：未找到 Python 解释器，无法校验进程归属，已拒绝发送停止信号。" >&2
  exit 1
fi

# Strictly cross-verify PID, command line, data_dir, port listener, metadata, and /api/health
# before sending any write request or signal.
INSPECT_OUT="$("$PY_BIN" - "$ROOT_DIR" "$DATA_DIR" "$RUNTIME_DIR" "$PORT" <<'PY'
import json
import os
import shlex
import socket
import subprocess
import sys
import urllib.error
import urllib.request

root_dir = os.path.realpath(sys.argv[1])
data_dir = os.path.realpath(sys.argv[2])
runtime_dir = os.path.realpath(sys.argv[3])
port = int(sys.argv[4])

pid_file = os.path.join(runtime_dir, f"tingbiao_{port}.pid")
meta_file = os.path.join(runtime_dir, "instance.json")

try:
    import psutil
except Exception:
    psutil = None


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if psutil is not None:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return False
        except Exception:
            return False
    return True


def read_pid_file() -> tuple[bool, int | None, str]:
    if not os.path.isfile(pid_file):
        return (False, None, "")
    try:
        raw = open(pid_file, "r", encoding="utf-8").read().strip()
    except OSError:
        return (True, None, "")
    if raw.isdigit():
        return (True, int(raw), raw)
    return (True, None, raw)


def read_meta() -> dict:
    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            obj = json.load(f)
            return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def find_listening_pids(target_port: int) -> list[int]:
    pids: set[int] = set()
    lsof_bin = "/usr/sbin/lsof" if os.path.exists("/usr/sbin/lsof") else "lsof"
    try:
        res = subprocess.run(
            [lsof_bin, "-nP", f"-iTCP:{target_port}", "-sTCP:LISTEN", "-t"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.isdigit():
                pids.add(int(line))
    except Exception:
        pass
    return sorted(pids)


def tcp_accepting(target_port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.35)
    try:
        return s.connect_ex(("127.0.0.1", target_port)) == 0
    except OSError:
        return False
    finally:
        s.close()


def get_proc_info(pid: int) -> dict:
    info = {"pid": pid, "cmdline": [], "cwd": None, "create_time": None, "listen_ports": set()}
    if psutil is not None:
        try:
            p = psutil.Process(pid)
            info["cmdline"] = p.cmdline() or []
            try:
                info["cwd"] = p.cwd()
            except Exception:
                pass
            try:
                info["create_time"] = float(p.create_time())
            except Exception:
                pass
            try:
                for c in p.net_connections(kind="tcp"):
                    if c.status == "LISTEN" and c.laddr:
                        info["listen_ports"].add(int(c.laddr.port))
            except Exception:
                pass
            return info
        except Exception:
            pass
    try:
        res = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            timeout=2,
        )
        cmd_str = res.stdout.strip()
        if cmd_str:
            info["cmdline"] = shlex.split(cmd_str)
    except Exception:
        pass
    return info


def parse_tingbiao_argv(cmdline: list[str], cwd: str | None) -> tuple[bool, int | None, str | None]:
    if len(cmdline) < 3:
        return (False, None, None)
    exe = os.path.basename(cmdline[0]).lower()
    if not exe.startswith("python"):
        return (False, None, None)
    mod_idx = -1
    i = 1
    while i < len(cmdline):
        tok = cmdline[i]
        if tok == "-c":
            return (False, None, None)
        if tok == "-m":
            if i + 1 < len(cmdline) and cmdline[i + 1] == "tingbiao":
                mod_idx = i + 2
                break
            return (False, None, None)
        if not tok.startswith("-"):
            return (False, None, None)
        i += 1
    if mod_idx < 0:
        return (False, None, None)

    parsed_port = None
    parsed_data = None
    j = mod_idx
    while j < len(cmdline):
        tok = cmdline[j]
        if tok == "--port" and j + 1 < len(cmdline):
            if cmdline[j + 1].isdigit():
                parsed_port = int(cmdline[j + 1])
            j += 2
            continue
        if tok.startswith("--port="):
            val = tok.split("=", 1)[1]
            if val.isdigit():
                parsed_port = int(val)
        elif tok == "--data-dir" and j + 1 < len(cmdline):
            parsed_data = cmdline[j + 1]
            j += 2
            continue
        elif tok.startswith("--data-dir="):
            parsed_data = tok.split("=", 1)[1]
        j += 1

    resolved_data = None
    if parsed_data:
        base = cwd or root_dir
        resolved_data = os.path.realpath(os.path.join(base, parsed_data))
    return (True, parsed_port, resolved_data)


def probe_health(target_port: int) -> tuple[int | None, dict | None]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{target_port}/api/health",
        headers={"Host": f"127.0.0.1:{target_port}"},
        method="GET",
    )
    try:
        with opener.open(req, timeout=2.0) as resp:
            status = getattr(resp, "status", 200)
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
            except Exception:
                body = None
            return (status, body if isinstance(body, dict) else None)
    except urllib.error.HTTPError as exc:
        return (exc.code, None)
    except Exception:
        return (None, None)


def health_matches_this_instance(body: dict | None) -> bool:
    if not isinstance(body, dict):
        return False
    if body.get("ok") is not True or body.get("host") != "127.0.0.1" or body.get("port") != port:
        return False
    if not isinstance(body.get("version"), str):
        return False
    asr = body.get("asr")
    if not isinstance(asr, dict) or "ready" not in asr or "model_name" not in asr:
        return False
    if not isinstance(body.get("feishu"), dict) or not isinstance(body.get("live"), dict):
        return False
    storage = body.get("storage")
    if not isinstance(storage, dict) or not isinstance(storage.get("data_dir"), str):
        return False
    return os.path.realpath(storage["data_dir"]) == data_dir


def verify_pid_is_this_instance(pid: int, meta: dict) -> tuple[bool, str]:
    pinfo = get_proc_info(pid)
    is_tb, arg_port, arg_data = parse_tingbiao_argv(pinfo["cmdline"], pinfo["cwd"])
    if not is_tb:
        cmd_preview = " ".join(pinfo["cmdline"][:4]) if pinfo["cmdline"] else "其他进程"
        return (False, f"PID={pid} 不是听标服务进程（{cmd_preview}）")

    eff_port = arg_port if arg_port is not None else (meta.get("port") if meta.get("pid") == pid else 18761)
    if eff_port != port:
        return (False, f"PID={pid} 属于其他端口的听标实例（端口={eff_port}，目标端口={port}）")

    if pinfo["listen_ports"] and port not in pinfo["listen_ports"]:
        ports_str = ",".join(str(x) for x in sorted(pinfo["listen_ports"]))
        return (False, f"PID={pid} 实际监听端口为 {ports_str}，与目标端口 {port} 不一致")

    eff_data = arg_data
    if eff_data is None and meta.get("pid") == pid and isinstance(meta.get("data_dir"), str):
        eff_data = os.path.realpath(meta["data_dir"])
    if eff_data is None and pinfo["cwd"]:
        eff_data = os.path.realpath(os.path.join(pinfo["cwd"], "data"))
    if eff_data != data_dir:
        return (False, f"PID={pid} 属于其他数据目录的听标实例（{eff_data or '未知'} != {data_dir}）")

    if meta.get("pid") == pid:
        if isinstance(meta.get("port"), int) and meta["port"] != port:
            return (False, f"PID={pid} 元数据端口不匹配（{meta['port']} != {port}）")
        if isinstance(meta.get("data_dir"), str) and os.path.realpath(meta["data_dir"]) != data_dir:
            return (False, f"PID={pid} 元数据数据目录不匹配")
        if isinstance(meta.get("create_time"), (int, float)) and pinfo["create_time"] is not None:
            if abs(pinfo["create_time"] - float(meta["create_time"])) > 2.5:
                return (False, f"PID={pid} 进程创建时间与实例记录不匹配（疑似 PID 复用）")
    return (True, "ok")


has_pid_file, file_pid, raw_pid = read_pid_file()
meta = read_meta()
listen_pids = find_listening_pids(port)
accepting = tcp_accepting(port)
port_busy = bool(listen_pids or accepting)

candidate_pid = None
if has_pid_file:
    if file_pid is None or not pid_alive(file_pid):
        if port_busy:
            print(f"STALE_DEAD_PID_PORT_BUSY\t{raw_pid}\t端口 127.0.0.1:{port} 当前被其他服务占用（监听 PID={listen_pids or '未知'}），已拒绝写入请求或发送信号。")
        else:
            print(f"STALE_DEAD_PID\t{raw_pid}\t")
        sys.exit(0)
    ok_proc, reason = verify_pid_is_this_instance(file_pid, meta)
    if not ok_proc:
        busy_flag = "1" if port_busy else "0"
        print(f"STALE_MISMATCH_PID\t{file_pid}\t{busy_flag}\t{reason}")
        sys.exit(0)
    candidate_pid = file_pid
else:
    # No PID file; check if this exact instance is nevertheless listening on PORT, or if a foreign service is there
    for lpid in listen_pids:
        ok_proc, _ = verify_pid_is_this_instance(lpid, meta)
        if ok_proc:
            candidate_pid = lpid
            break
    if candidate_pid is None:
        if port_busy:
            descs = []
            for lpid in listen_pids:
                pinfo = get_proc_info(lpid)
                cmd_preview = " ".join(pinfo["cmdline"][:4]) if pinfo["cmdline"] else "未知进程"
                descs.append(f"PID={lpid} ({cmd_preview})")
            desc = ", ".join(descs) if descs else "未知非听标进程"
            print(f"PORT_OCCUPIED_FOREIGN\t端口 127.0.0.1:{port} 被非本听标实例占用（{desc}），已拒绝发送停止请求或任何信号。")
        else:
            print("NOT_RUNNING\t")
        sys.exit(0)

# Cross-verify port ownership and /api/health before any POST or SIGTERM
if listen_pids and candidate_pid not in listen_pids:
    print(f"PORT_CONFLICT\t端口 127.0.0.1:{port} 的实际监听进程（{listen_pids}）与目标 PID={candidate_pid} 不一致，已拒绝写入或发送信号。")
    sys.exit(0)

health_verified = "0"
if port_busy:
    h_status, h_body = probe_health(port)
    if h_status is not None:
        if h_status == 200 and health_matches_this_instance(h_body):
            health_verified = "1"
        else:
            print(f"PORT_CONFLICT\t端口 127.0.0.1:{port} 的 /api/health 响应校验未通过（HTTP={h_status}），已拒绝发送停止请求或信号。")
            sys.exit(0)

print(f"STOP_TARGET\t{candidate_pid}\t{health_verified}")
PY
)"

cleanup_pid_if_matches() {
  local expected="$1"
  if [[ -f "$PID_FILE" ]]; then
    local cur
    cur="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ "$cur" == "$expected" ]]; then
      rm -f "$PID_FILE" 2>/dev/null || true
    fi
  fi
}

cleanup_meta_if_matches() {
  local expected_pid="$1"
  if [[ -f "$META_FILE" ]]; then
    "$PY_BIN" - "$META_FILE" "$expected_pid" <<'PY' 2>/dev/null || true
import json, os, sys
path, exp = sys.argv[1], sys.argv[2]
try:
    data = json.loads(open(path, "r", encoding="utf-8").read())
    if str(data.get("pid", "")) == exp:
        os.unlink(path)
except Exception:
    pass
PY
  fi
}

IFS=$'\t' read -r ACTION A1 A2 A3 <<< "$INSPECT_OUT"

case "$ACTION" in
  NOT_RUNNING)
    echo "未找到运行中的听标 PID 文件（${PID_FILE}）。"
    exit 0
    ;;
  STALE_DEAD_PID)
    cleanup_pid_if_matches "$A1"
    cleanup_meta_if_matches "$A1"
    echo "听标服务未在运行，已清理旧 PID 文件。"
    exit 0
    ;;
  STALE_DEAD_PID_PORT_BUSY)
    cleanup_pid_if_matches "$A1"
    cleanup_meta_if_matches "$A1"
    echo "错误：旧 PID 文件对应进程已退出，已清理 PID 文件；但${A2}" >&2
    exit 1
    ;;
  STALE_MISMATCH_PID)
    cleanup_pid_if_matches "$A1"
    echo "检测到陈旧或不匹配的 PID 文件（${A3}，属于其他进程或非本实例），已拒绝误杀并清理 PID 文件。"
    if [[ "$A2" == "1" ]]; then
      echo "错误：端口 127.0.0.1:${PORT} 当前被其他服务占用，已拒绝向该端口写入请求或发送信号。" >&2
      exit 1
    fi
    exit 0
    ;;
  PORT_OCCUPIED_FOREIGN|PORT_CONFLICT)
    echo "错误：${A1}" >&2
    exit 1
    ;;
  STOP_TARGET)
    TARGET_PID="$A1"
    HEALTH_VERIFIED="$A2"
    ;;
  *)
    echo "错误：无法识别实例校验结果（${INSPECT_OUT}），已拒绝发送任何信号。" >&2
    exit 1
    ;;
esac

# Best-effort graceful session stop ONLY after HTTP /api/health & process identity are verified
if [[ "$HEALTH_VERIFIED" == "1" ]]; then
  curl --noproxy '*' -fsS --max-time 5 -X POST "${URL}/api/sessions/stop" >/dev/null 2>&1 || true
fi

echo "正在优雅停止听标服务（PID=${TARGET_PID}，端口=${PORT}）..."
kill -TERM "$TARGET_PID" >/dev/null 2>&1 || true

MAX_TICKS=$((STOP_TIMEOUT_SEC * 5))
for _ in $(seq 1 "$MAX_TICKS"); do
  if ! kill -0 "$TARGET_PID" >/dev/null 2>&1; then
    cleanup_pid_if_matches "$TARGET_PID"
    cleanup_meta_if_matches "$TARGET_PID"
    echo "听标服务已安全停止。"
    exit 0
  fi
  sleep 0.2
done

# Do NOT actively SIGKILL on timeout to protect active recordings and SQLite integrity
echo "错误：等待听标服务优雅退出超时（PID=${TARGET_PID}，端口=${PORT}，等待 ${STOP_TIMEOUT_SEC}s）。为保护录音与数据库，未执行强制结束（SIGKILL）。" >&2
echo "请查看日志：${LOG_FILE}，确认收尾完成后再决定是否重试停止。" >&2
exit 1

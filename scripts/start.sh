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

DATA_DIR_RAW="${TINGBIAO_DATA_DIR:-$ROOT_DIR/data}"
mkdir -p "$DATA_DIR_RAW"
chmod 700 "$DATA_DIR_RAW" 2>/dev/null || true
DATA_DIR="$(cd "$DATA_DIR_RAW" && pwd -P)"

RUNTIME_DIR_RAW="${TINGBIAO_RUNTIME_DIR:-$DATA_DIR/.runtime}"
mkdir -p "$RUNTIME_DIR_RAW"
chmod 700 "$RUNTIME_DIR_RAW" 2>/dev/null || true
RUNTIME_DIR="$(cd "$RUNTIME_DIR_RAW" && pwd -P)"

MODELS_DIR_RAW="${TINGBIAO_MODELS_DIR:-$ROOT_DIR/models}"
if [[ -d "$MODELS_DIR_RAW" ]]; then
  MODELS_DIR="$(cd "$MODELS_DIR_RAW" && pwd -P)"
elif [[ "$MODELS_DIR_RAW" == /* ]]; then
  MODELS_DIR="$MODELS_DIR_RAW"
else
  MODELS_DIR="$(pwd -P)/$MODELS_DIR_RAW"
fi

cd "$ROOT_DIR"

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

open_browser() {
  if [[ "${TINGBIAO_NO_BROWSER:-0}" == "1" ]]; then
    return 0
  fi
  if [[ -d "/Applications/Google Chrome.app" ]]; then
    open -a "Google Chrome" "$URL" >/dev/null 2>&1 || open "$URL" >/dev/null 2>&1 || true
  else
    open "$URL" >/dev/null 2>&1 || true
  fi
}

# Serialize rapid / concurrent startups for the same runtime directory
START_LOCK_DIR="$RUNTIME_DIR/.start.lock.d"
LOCK_ACQUIRED=0
cleanup_start_lock() {
  if [[ "$LOCK_ACQUIRED" == "1" ]]; then
    rm -rf "$START_LOCK_DIR" 2>/dev/null || true
  fi
}
trap cleanup_start_lock EXIT

acquire_start_lock() {
  local deadline=$((SECONDS + 45))
  local empty_seen=0
  while true; do
    if mkdir "$START_LOCK_DIR" 2>/dev/null; then
      printf '%s\n' "$$" > "$START_LOCK_DIR/pid"
      LOCK_ACQUIRED=1
      return 0
    fi
    if [[ -f "$START_LOCK_DIR/pid" ]]; then
      empty_seen=0
      local holder_pid
      holder_pid="$(cat "$START_LOCK_DIR/pid" 2>/dev/null || true)"
      if [[ "$holder_pid" =~ ^[0-9]+$ ]] && ! kill -0 "$holder_pid" >/dev/null 2>&1; then
        rm -rf "$START_LOCK_DIR" 2>/dev/null || true
        continue
      fi
    else
      empty_seen=$((empty_seen + 1))
      if (( empty_seen >= 20 )); then
        rm -rf "$START_LOCK_DIR" 2>/dev/null || true
        empty_seen=0
        continue
      fi
    fi
    if (( SECONDS >= deadline )); then
      echo "错误：等待同数据目录并发启动锁超时（${START_LOCK_DIR}），请检查是否有未结束的启动任务。" >&2
      return 1
    fi
    sleep 0.1
  done
}

# Cross-verify port listener, process identity, data_dir lock/metadata, and /api/health
inspect_instance() {
  local py_bin
  py_bin="$(pick_python)"
  if [[ -z "$py_bin" ]]; then
    printf 'NO_PYTHON\t未找到 Python 解释器\n'
    return 0
  fi
  "$py_bin" - "$ROOT_DIR" "$DATA_DIR" "$RUNTIME_DIR" "$PORT" "${1:-0}" <<'PY'
import errno
import fcntl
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
expected_pid = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5].isdigit() else 0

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


def read_meta():
    path = os.path.join(runtime_dir, "instance.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
            return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def is_lock_held() -> bool:
    path = os.path.join(runtime_dir, "instance.lock")
    if not os.path.exists(path):
        return False
    fd = None
    try:
        fd = os.open(path, os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return True
        return False
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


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
    if body.get("ok") is not True:
        return False
    if body.get("host") != "127.0.0.1":
        return False
    if body.get("port") != port:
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


meta = read_meta()
lock_held = is_lock_held()

if lock_held and meta:
    m_pid = meta.get("pid")
    m_port = meta.get("port")
    if isinstance(m_pid, int) and pid_alive(m_pid) and isinstance(m_port, int) and m_port != port:
        print(f"DATA_DIR_BUSY_OTHER_PORT\t数据目录 {data_dir} 已被听标实例（PID={m_pid}，端口={m_port}）占用，不能在同一数据目录同时启动端口 {port}。")
        sys.exit(0)

listen_pids = find_listening_pids(port)
accepting = tcp_accepting(port)

if listen_pids or accepting:
    matched_tingbiao = None
    other_tingbiao = None
    foreign_desc = []

    for lpid in listen_pids:
        pinfo = get_proc_info(lpid)
        is_tb, arg_port, arg_data = parse_tingbiao_argv(pinfo["cmdline"], pinfo["cwd"])
        if is_tb:
            eff_port = arg_port if arg_port is not None else (meta.get("port") if meta.get("pid") == lpid else 18761)
            eff_data = arg_data
            if eff_data is None and meta.get("pid") == lpid and isinstance(meta.get("data_dir"), str):
                eff_data = os.path.realpath(meta["data_dir"])
            if eff_data is None and pinfo["cwd"]:
                eff_data = os.path.realpath(os.path.join(pinfo["cwd"], "data"))

            if eff_port == port and eff_data == data_dir:
                matched_tingbiao = (lpid, pinfo)
            else:
                other_tingbiao = (lpid, eff_port, eff_data)
        else:
            cmd_preview = " ".join(pinfo["cmdline"][:4]) if pinfo["cmdline"] else "未知命令"
            foreign_desc.append(f"PID={lpid} ({cmd_preview})")

    if matched_tingbiao is not None:
        mpid, mpinfo = matched_tingbiao
        if expected_pid and mpid != expected_pid:
            print(f"PORT_OCCUPIED_FOREIGN\t端口 127.0.0.1:{port} 已被另一进程（PID={mpid}）监听，与预期启动进程 PID={expected_pid} 不一致。")
            sys.exit(0)
        if lock_held and isinstance(meta.get("pid"), int) and meta.get("pid") != mpid:
            print(f"PORT_OCCUPIED_OTHER_TINGBIAO\t端口 127.0.0.1:{port} 的监听进程（PID={mpid}）与当前数据目录实例锁（PID={meta.get('pid')}）不一致。")
            sys.exit(0)
        if isinstance(meta.get("create_time"), (int, float)) and mpinfo["create_time"] is not None and meta.get("pid") == mpid:
            if abs(mpinfo["create_time"] - float(meta["create_time"])) > 2.5:
                print(f"PORT_OCCUPIED_FOREIGN\t端口 127.0.0.1:{port} 进程启动时间与本实例记录不匹配。")
                sys.exit(0)

        h_status, h_body = probe_health(port)
        if h_status == 200 and health_matches_this_instance(h_body):
            asr = h_body.get("asr", {})
            asr_ready = "1" if asr.get("ready") else "0"
            asr_err = str(asr.get("error") or "").replace("\t", " ").replace("\n", " ")
            print(f"REUSE_HEALTHY\t{mpid}\t{asr_ready}\t{asr_err}")
            sys.exit(0)
        if h_status is None:
            print(f"PORT_STARTING_THIS_INSTANCE\t{mpid}")
            sys.exit(0)
        print(f"PORT_OCCUPIED_FOREIGN\t端口 127.0.0.1:{port} 的 /api/health 响应校验未通过（HTTP={h_status}），拒绝复用。")
        sys.exit(0)

    if other_tingbiao is not None:
        opid, oport, odata = other_tingbiao
        print(f"PORT_OCCUPIED_OTHER_TINGBIAO\t端口 127.0.0.1:{port} 已被另一个听标实例占用（PID={opid}，数据目录={odata or '未知'}），与当前数据目录 {data_dir} 不一致。")
        sys.exit(0)

    desc = ", ".join(foreign_desc) if foreign_desc else "未知非听标进程"
    print(f"PORT_OCCUPIED_FOREIGN\t端口 127.0.0.1:{port} 已被非听标服务占用（{desc}），拒绝复用并拒绝打开浏览器。")
    sys.exit(0)

if lock_held:
    m_pid = meta.get("pid")
    m_port = meta.get("port")
    if isinstance(m_pid, int) and pid_alive(m_pid) and m_port == port:
        print(f"PORT_STARTING_THIS_INSTANCE\t{m_pid}")
    else:
        print(f"DATA_DIR_BUSY_OTHER_PORT\t数据目录 {data_dir} 已被另一听标实例锁定（PID={m_pid or '未知'}，端口={m_port or '未知'}）。")
    sys.exit(0)

print("FREE\tok")
PY
}

check_model_ready() {
  "$ROOT_DIR/.venv/bin/python" - "$DATA_DIR" "$MODELS_DIR" "$PORT" <<'PY'
import sys
from tingbiao.config import load_settings

data_dir, models_dir, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
settings = load_settings(data_dir=data_dir, models_dir=models_dir, port=port)
target_dir = settings.models_dir / settings.model_name
mf = settings.resolve_model_files()
if mf is None:
    if target_dir.exists():
        print(f"INCOMPLETE\t模型目录存在但缺少必需文件：{target_dir}")
    else:
        print(f"MISSING\t未找到本地语音识别模型目录：{target_dir}")
    sys.exit(0)

bad = []
checks = [
    ("tokens", mf.tokens, 100),
    ("encoder", mf.encoder, 1024),
    ("decoder", mf.decoder, 1024),
    ("joiner", mf.joiner, 1024),
]
for label, path, min_size in checks:
    try:
        st = path.stat()
        if not path.is_file() or st.st_size < min_size:
            bad.append(f"{label}({path.name}, {st.st_size}B)")
    except OSError:
        bad.append(f"{label}({path.name}, 不可读)")

if bad:
    print(f"INCOMPLETE\t本地模型文件不完整或已损坏：{', '.join(bad)}（目录：{mf.model_dir}）")
else:
    print(f"OK\t{mf.model_dir}")
PY
}

acquire_start_lock

# 1. Inspect current port & data_dir ownership before doing anything
INSPECT_OUT="$(inspect_instance 0)"
IFS=$'\t' read -r STATE ARG1 ARG2 ARG3 <<< "$INSPECT_OUT"

case "$STATE" in
  REUSE_HEALTHY)
    echo "听标已在运行（PID=${ARG1}），经进程/数据目录/端口交叉确认后直接复用：${URL}"
    if [[ "${ARG2:-1}" != "1" ]]; then
      echo "警告：当前实例语音模型未就绪（${ARG3:-未知原因}）。请运行：./scripts/install.sh 或 .venv/bin/python scripts/download_model.py --models-dir \"${MODELS_DIR}\" --force" >&2
    fi
    open_browser
    exit 0
    ;;
  PORT_STARTING_THIS_INSTANCE)
    echo "检测到同数据目录听标实例正在启动（PID=${ARG1}），等待就绪..."
    for _ in $(seq 1 60); do
      INSPECT_OUT="$(inspect_instance "$ARG1")"
      IFS=$'\t' read -r STATE2 P2 ASR_OK2 ASR_ERR2 <<< "$INSPECT_OUT"
      if [[ "$STATE2" == "REUSE_HEALTHY" ]]; then
        echo "听标已就绪并复用（PID=${P2}）：${URL}"
        if [[ "${ASR_OK2:-1}" != "1" ]]; then
          echo "警告：本地语音模型未就绪（${ASR_ERR2:-未知原因}）。请运行：./scripts/install.sh 或 .venv/bin/python scripts/download_model.py --models-dir \"${MODELS_DIR}\" --force" >&2
        fi
        open_browser
        exit 0
      fi
      if ! kill -0 "$ARG1" >/dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
    echo "错误：等待已有听标实例（PID=${ARG1}）就绪超时，请查看日志：${LOG_FILE}" >&2
    exit 1
    ;;
  DATA_DIR_BUSY_OTHER_PORT|PORT_OCCUPIED_OTHER_TINGBIAO|PORT_OCCUPIED_FOREIGN)
    echo "错误：${ARG1}" >&2
    echo "提示：未向该进程写入任何数据或发送信号，也未打开浏览器。如需更换端口或数据目录，可设置 TINGBIAO_PORT 与 TINGBIAO_DATA_DIR。" >&2
    exit 1
    ;;
  FREE|NO_PYTHON)
    ;;
  *)
    echo "错误：无法确认实例状态（${INSPECT_OUT}）。" >&2
    exit 1
    ;;
esac

# 2. Ensure isolated venv exists
if [[ ! -x "$ROOT_DIR/.venv/bin/python" ]]; then
  echo "未检测到项目隔离虚拟环境 (.venv)，正在自动执行安装脚本..."
  "$ROOT_DIR/scripts/install.sh"
fi

# 3. Verify local ASR model files are present and complete
MODEL_OUT="$(check_model_ready)"
IFS=$'\t' read -r MODEL_STATE MODEL_MSG <<< "$MODEL_OUT"
if [[ "$MODEL_STATE" != "OK" ]]; then
  echo "错误：${MODEL_MSG}" >&2
  echo "可操作修复方案：" >&2
  echo "  1) 仅修复/重装语音识别模型：\"$ROOT_DIR/.venv/bin/python\" \"$ROOT_DIR/scripts/download_model.py\" --models-dir \"$MODELS_DIR\" --force" >&2
  echo "  2) 完整校验并重装环境与模型：\"$ROOT_DIR/scripts/install.sh\"" >&2
  if [[ "${TINGBIAO_AUTO_REPAIR_MODEL:-0}" == "1" ]]; then
    echo "已启用 TINGBIAO_AUTO_REPAIR_MODEL=1，正在自动重新下载模型..."
    "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/scripts/download_model.py" --models-dir "$MODELS_DIR" --force
    MODEL_OUT="$(check_model_ready)"
    IFS=$'\t' read -r MODEL_STATE MODEL_MSG <<< "$MODEL_OUT"
    if [[ "$MODEL_STATE" != "OK" ]]; then
      echo "错误：模型自动修复后仍不完整：${MODEL_MSG}" >&2
      exit 1
    fi
  else
    exit 1
  fi
fi

# 4. Launch server bound strictly to 127.0.0.1 with explicit port/data-dir/models-dir
echo "正在启动听标本机服务（${URL}）..."
nohup "$ROOT_DIR/.venv/bin/python" -m tingbiao \
  --port "$PORT" \
  --data-dir "$DATA_DIR" \
  --models-dir "$MODELS_DIR" \
  >>"$LOG_FILE" 2>&1 </dev/null &
SERVER_PID=$!

for _ in $(seq 1 60); do
  if ! kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    echo "听标启动失败，最近日志如下：" >&2
    tail -n 30 "$LOG_FILE" >&2 || true
    exit 1
  fi
  INSPECT_OUT="$(inspect_instance "$SERVER_PID")"
  IFS=$'\t' read -r STATE2 P2 ASR_OK2 ASR_ERR2 <<< "$INSPECT_OUT"
  if [[ "$STATE2" == "REUSE_HEALTHY" && "$P2" == "$SERVER_PID" ]]; then
    echo "听标已就绪（PID=${SERVER_PID}）：${URL}"
    echo "数据保存目录：${DATA_DIR}"
    echo "运行日志：${LOG_FILE}"
    if [[ "${ASR_OK2:-1}" != "1" ]]; then
      echo "警告：本地语音识别模型加载失败（${ASR_ERR2:-未知错误}），请运行以下命令修复：" >&2
      echo "  \"$ROOT_DIR/.venv/bin/python\" \"$ROOT_DIR/scripts/download_model.py\" --models-dir \"$MODELS_DIR\" --force" >&2
      echo "  或 \"$ROOT_DIR/scripts/install.sh\"" >&2
    fi
    open_browser
    exit 0
  fi
  sleep 0.5
done

echo "错误：等待听标服务就绪超时，请查看日志：${LOG_FILE}" >&2
exit 1

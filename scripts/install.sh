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
MODELS_DIR_RAW="${TINGBIAO_MODELS_DIR:-$ROOT_DIR/models}"
if [[ -d "$MODELS_DIR_RAW" ]]; then
  MODELS_DIR="$(cd "$MODELS_DIR_RAW" && pwd -P)"
elif [[ "$MODELS_DIR_RAW" == /* ]]; then
  MODELS_DIR="$MODELS_DIR_RAW"
else
  MODELS_DIR="$(pwd -P)/$MODELS_DIR_RAW"
fi
cd "$ROOT_DIR"

echo "=== 听标（TingBiao）本地环境安装 ==="

check_writable_target() {
  local target="$1"
  local label="$2"
  local probe="$target"
  while [[ ! -e "$probe" ]]; do
    local parent
    parent="$(dirname "$probe")"
    if [[ "$parent" == "$probe" ]]; then
      break
    fi
    probe="$parent"
  done
  if [[ ! -w "$probe" ]]; then
    echo "错误：${label}不可写（${probe}）。请将项目复制到本机可写目录后重新运行 ./scripts/install.sh。" >&2
    exit 1
  fi
}

check_writable_target "$ROOT_DIR" "项目目录"
if [[ -e "$ROOT_DIR/.venv" ]]; then
  check_writable_target "$ROOT_DIR/.venv" "虚拟环境目录 (.venv)"
fi
check_writable_target "$MODELS_DIR" "模型存放目录"

if [[ ! -f "$ROOT_DIR/uv.lock" ]]; then
  echo "错误：未找到依赖锁文件 uv.lock（${ROOT_DIR}/uv.lock），拒绝执行未锁定依赖的安装。" >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "错误：未找到 uv，请先安装 uv（例如 brew install uv 或参考 https://docs.astral.sh/uv/）。" >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "警告：未找到 ffmpeg，B 站公开直播拉流需要 ffmpeg（可用 brew install ffmpeg 安装）。" >&2
fi

echo "[1/3] 按锁文件 uv.lock 同步隔离 Python 3.12 虚拟环境与固定依赖..."
uv sync --locked --python 3.12 --extra dev

check_model_files() {
  "$ROOT_DIR/.venv/bin/python" - "$MODELS_DIR" <<'PY'
import sys
from tingbiao.config import load_settings

settings = load_settings(models_dir=sys.argv[1])
target_dir = settings.models_dir / settings.model_name
mf = settings.resolve_model_files()
if mf is None:
    print("INCOMPLETE" if target_dir.exists() else "MISSING")
    sys.exit(0)

checks = [(mf.tokens, 100), (mf.encoder, 1024), (mf.decoder, 1024), (mf.joiner, 1024)]
for path, min_size in checks:
    try:
        if not path.is_file() or path.stat().st_size < min_size:
            print("INCOMPLETE")
            sys.exit(0)
    except OSError:
        print("INCOMPLETE")
        sys.exit(0)
print("OK")
PY
}

verify_engine_load() {
  "$ROOT_DIR/.venv/bin/python" - "$MODELS_DIR" <<'PY'
import sys
from tingbiao.config import load_settings
from tingbiao.asr_engine import StreamingASREngine

st = StreamingASREngine(load_settings(models_dir=sys.argv[1])).load()
if not st.ready:
    print(st.error or "未知加载错误", file=sys.stderr)
    sys.exit(1)
print("引擎就绪:", st.model_name, st.variant)
PY
}

echo "[2/3] 检查并安装官方中英双语流式语音识别模型..."
MODEL_STATUS="$(check_model_files)"
if [[ "$MODEL_STATUS" == "INCOMPLETE" ]]; then
  echo "检测到本地模型目录不完整或文件损坏，正在使用 --force 重新下载修复..."
  if ! "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/scripts/download_model.py" --models-dir "$MODELS_DIR" --force; then
    echo "错误：模型修复下载失败。请检查网络后重试：\"$ROOT_DIR/.venv/bin/python\" \"$ROOT_DIR/scripts/download_model.py\" --models-dir \"$MODELS_DIR\" --force" >&2
    exit 1
  fi
elif [[ "$MODEL_STATUS" == "MISSING" ]]; then
  if ! "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/scripts/download_model.py" --models-dir "$MODELS_DIR"; then
    echo "错误：模型下载失败。请检查网络后重试：./scripts/install.sh 或 \"$ROOT_DIR/.venv/bin/python\" \"$ROOT_DIR/scripts/download_model.py\" --models-dir \"$MODELS_DIR\" --force" >&2
    exit 1
  fi
else
  echo "本地识别模型文件完整，跳过重复下载。"
fi

echo "[3/3] 校验本地识别引擎加载..."
if ! verify_engine_load; then
  echo "检测到本地模型无法正常加载，尝试强制重新下载模型并二次校验..." >&2
  if ! "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/scripts/download_model.py" --models-dir "$MODELS_DIR" --force || ! verify_engine_load; then
    echo "错误：本地识别引擎校验失败。请尝试手动清理模型目录后重新安装：" >&2
    echo "  \"$ROOT_DIR/.venv/bin/python\" \"$ROOT_DIR/scripts/download_model.py\" --models-dir \"$MODELS_DIR\" --force" >&2
    echo "  或重新运行：\"$ROOT_DIR/scripts/install.sh\"" >&2
    exit 1
  fi
fi

echo ""
echo "安装完成！你可以双击「启动听标.command」或运行 ./scripts/start.sh 启动本机工作台。"

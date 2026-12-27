#!/usr/bin/env python3
"""Download and verify the official sherpa-onnx bilingual zh-en streaming ASR model."""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import httpx

from tingbiao.config import DEFAULT_MODEL_NAME, DEFAULT_MODEL_URL, load_settings


def download_model(models_dir: Path | None = None, force: bool = False) -> Path:
    settings = load_settings(models_dir=models_dir)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    target_dir = settings.models_dir / DEFAULT_MODEL_NAME

    if not force and settings.resolve_model_files() is not None:
        mf = settings.resolve_model_files()
        assert mf is not None
        print(f"[download_model] 模型已就绪: {mf.model_dir} (variant={mf.variant})")
        return mf.model_dir

    if force and target_dir.exists():
        shutil.rmtree(target_dir)

    print(f"[download_model] 正在从官方仓库下载模型:\n  {DEFAULT_MODEL_URL}")
    print(f"[download_model] 目标目录: {settings.models_dir}")

    with tempfile.TemporaryDirectory(prefix="tingbiao_model_") as tmp:
        archive_path = Path(tmp) / f"{DEFAULT_MODEL_NAME}.tar.bz2"
        with httpx.stream("GET", DEFAULT_MODEL_URL, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", "0"))
            downloaded = 0
            last_pct = -1
            with archive_path.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 10 or pct == 100:
                            last_pct = pct
                            mb_done = downloaded / (1024 * 1024)
                            mb_total = total / (1024 * 1024)
                            print(f"  下载进度: {pct:3d}% ({mb_done:.1f} / {mb_total:.1f} MB)", flush=True)

        print("[download_model] 正在校验并解压模型包...")
        with tarfile.open(archive_path, "r:bz2") as tar:
            # Safe extraction: reject absolute paths or path traversal
            dest_root = settings.models_dir.resolve()
            for member in tar.getmembers():
                member_path = (dest_root / member.name).resolve()
                if not str(member_path).startswith(str(dest_root)):
                    raise RuntimeError(f"不安全的归档路径: {member.name}")
            tar.extractall(path=dest_root, filter="data")

    mf = settings.resolve_model_files()
    if mf is None:
        raise RuntimeError(f"模型解压完成但缺少必需文件: {target_dir}")

    print(f"[download_model] 模型安装成功: {mf.model_dir}")
    print(f"  encoder: {mf.encoder.name}")
    print(f"  decoder: {mf.decoder.name}")
    print(f"  joiner : {mf.joiner.name}")
    print(f"  tokens : {mf.tokens.name}")
    return mf.model_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="下载听标本地中文流式语音识别模型")
    parser.add_argument("--models-dir", type=Path, default=None, help="模型存放目录")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    args = parser.parse_args()
    try:
        download_model(models_dir=args.models_dir, force=args.force)
        return 0
    except Exception as exc:
        print(f"[download_model] 失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

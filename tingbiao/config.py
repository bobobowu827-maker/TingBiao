"""Configuration and path helpers for TingBiao (听标)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PORT = 18761
DEFAULT_MODEL_NAME = "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
DEFAULT_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{DEFAULT_MODEL_NAME}.tar.bz2"
)


@dataclass(frozen=True)
class ModelFiles:
    model_dir: Path
    tokens: Path
    encoder: Path
    decoder: Path
    joiner: Path
    variant: str  # "fp32" or "int8"


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    data_dir: Path
    recordings_dir: Path
    exports_dir: Path
    db_path: Path
    runtime_dir: Path
    models_dir: Path
    model_name: str
    sample_rate: int = 16000
    default_cooldown_sec: int = 60
    max_utterance_sec: float = 18.0
    asr_num_threads: int = 2
    model_precision: str = "fp32"
    allow_test_webhook_loopback: bool = False

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def resolve_model_files(self) -> ModelFiles | None:
        """Locate required sherpa-onnx transducer files if installed."""
        model_dir = self.models_dir / self.model_name
        if not model_dir.is_dir():
            return None

        tokens = model_dir / "tokens.txt"
        decoder = model_dir / "decoder-epoch-99-avg-1.onnx"
        if not tokens.is_file() or not decoder.is_file():
            # Generic fallback discovery inside directory
            toks = list(model_dir.glob("*tokens*.txt"))
            decs = [p for p in model_dir.glob("*decoder*.onnx") if "int8" not in p.name]
            if not decs:
                decs = list(model_dir.glob("*decoder*.onnx"))
            if not toks or not decs:
                return None
            tokens = toks[0]
            decoder = decs[0]

        fp32_enc = model_dir / "encoder-epoch-99-avg-1.onnx"
        fp32_joi = model_dir / "joiner-epoch-99-avg-1.onnx"
        int8_enc = model_dir / "encoder-epoch-99-avg-1.int8.onnx"
        int8_joi = model_dir / "joiner-epoch-99-avg-1.int8.onnx"

        prefer_int8 = self.model_precision.lower() == "int8"
        if prefer_int8 and int8_enc.is_file() and int8_joi.is_file():
            return ModelFiles(model_dir, tokens, int8_enc, decoder, int8_joi, "int8")
        if fp32_enc.is_file() and fp32_joi.is_file():
            return ModelFiles(model_dir, tokens, fp32_enc, decoder, fp32_joi, "fp32")
        if int8_enc.is_file() and int8_joi.is_file():
            return ModelFiles(model_dir, tokens, int8_enc, decoder, int8_joi, "int8")

        # Fallback glob
        encs = list(model_dir.glob("*encoder*.onnx"))
        jois = list(model_dir.glob("*joiner*.onnx"))
        if encs and jois:
            variant = "int8" if "int8" in encs[0].name else "fp32"
            return ModelFiles(model_dir, tokens, encs[0], decoder, jois[0], variant)
        return None


def load_settings(
    *,
    data_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    port: int | None = None,
) -> Settings:
    """Build settings from explicit overrides or environment variables.

    Host is strictly bound to 127.0.0.1 (loopback only).
    """
    resolved_data = Path(
        data_dir or os.environ.get("TINGBIAO_DATA_DIR") or (PROJECT_ROOT / "data")
    ).resolve()
    resolved_models = Path(
        models_dir or os.environ.get("TINGBIAO_MODELS_DIR") or (PROJECT_ROOT / "models")
    ).resolve()
    resolved_runtime = Path(
        os.environ.get("TINGBIAO_RUNTIME_DIR") or (resolved_data / ".runtime")
    ).resolve()
    env_port = (os.environ.get("TINGBIAO_PORT") or "").strip()
    resolved_port = int(port if port is not None else (env_port or DEFAULT_PORT))
    model_name = os.environ.get("TINGBIAO_MODEL_NAME") or DEFAULT_MODEL_NAME
    model_precision = os.environ.get("TINGBIAO_MODEL_PRECISION") or "fp32"
    asr_threads = int(os.environ.get("TINGBIAO_ASR_THREADS") or "2")
    allow_test_hook = (
        os.environ.get("TINGBIAO_TEST_WEBHOOK_ALLOWLIST", "").strip() == "127.0.0.1"
    )

    return Settings(
        host="127.0.0.1",
        port=resolved_port,
        data_dir=resolved_data,
        recordings_dir=resolved_data / "recordings",
        exports_dir=resolved_data / "exports",
        db_path=resolved_data / "tingbiao.db",
        runtime_dir=resolved_runtime,
        models_dir=resolved_models,
        model_name=model_name,
        asr_num_threads=max(1, min(8, asr_threads)),
        model_precision=model_precision,
        allow_test_webhook_loopback=allow_test_hook,
    )

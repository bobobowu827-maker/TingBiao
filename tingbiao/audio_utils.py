"""Audio utilities: streaming crash-safe WAV writer, RIFF cue/labl markers, resampling, RMS."""

from __future__ import annotations

import math
import os
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tingbiao.security import PRIVATE_FILE_MODE, open_private_binary_write

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit signed PCM (s16le)


@dataclass(frozen=True)
class WavCueMarker:
    cue_id: int
    sample_offset: int
    label: str


def compute_rms_and_dbfs(pcm_int16: np.ndarray) -> tuple[float, float, float]:
    """Return (rms_linear_0_1, dbfs, ui_meter_0_1)."""
    if pcm_int16.size == 0:
        return 0.0, -96.0, 0.0
    f = pcm_int16.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(f * f)))
    if rms <= 1e-6:
        return 0.0, -96.0, 0.0
    dbfs = 20.0 * math.log10(rms)
    # Map [-60 dBFS, -6 dBFS] -> [0.0, 1.0] for responsive UI level bar
    meter = max(0.0, min(1.0, (dbfs + 60.0) / 54.0))
    return rms, dbfs, meter


def resample_float32_to_16k(samples: np.ndarray, src_rate: int, dst_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Resample mono float32 audio in [-1, 1] to dst_rate with anti-aliasing low-pass filter."""
    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.asarray(samples, dtype=np.float32)
    if src_rate <= 0:
        raise ValueError(f"无效采样率: {src_rate}")
    if src_rate == dst_rate:
        return np.clip(arr, -1.0, 1.0)

    # Anti-aliasing windowed-sinc FIR lowpass when downsampling
    if src_rate > dst_rate and arr.size >= 16:
        cutoff = 0.45 * (dst_rate / src_rate)
        num_taps = min(31, arr.size | 1)
        if num_taps % 2 == 0:
            num_taps -= 1
        if num_taps >= 5:
            half = num_taps // 2
            n = np.arange(-half, half + 1, dtype=np.float32)
            h = np.sinc(2.0 * cutoff * n) * np.hanning(num_taps).astype(np.float32)
            s = float(np.sum(h))
            if s > 0:
                h /= s
            arr = np.convolve(arr, h, mode="same").astype(np.float32)

    dst_len = max(1, int(round(arr.size * dst_rate / src_rate)))
    if dst_len == arr.size:
        return np.clip(arr, -1.0, 1.0)
    src_positions = np.linspace(0.0, float(arr.size - 1), num=dst_len, dtype=np.float64)
    idx = np.arange(arr.size, dtype=np.float64)
    out = np.interp(src_positions, idx, arr).astype(np.float32)
    return np.clip(out, -1.0, 1.0)


def float32_to_int16(samples: np.ndarray) -> np.ndarray:
    if samples.size == 0:
        return np.zeros(0, dtype=np.int16)
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16)


def int16_to_float32(samples: np.ndarray) -> np.ndarray:
    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)
    return samples.astype(np.float32) / 32768.0


class StreamingWavWriter:
    """Crash-resilient incremental 16kHz mono s16le WAV writer.

    Periodically flushes data and rewrites the 44-byte RIFF/data header so even
    an unexpected process crash leaves a valid, playable WAV file on disk.
    """

    HEADER_SIZE = 44

    def __init__(
        self,
        path: Path,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        sample_width: int = SAMPLE_WIDTH,
        header_sync_bytes: int = SAMPLE_RATE * SAMPLE_WIDTH * 2,  # every ~2s
    ) -> None:
        self.path = path
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self._header_sync_bytes = header_sync_bytes
        self._bytes_written = 0
        self._bytes_since_sync = 0
        self._closed = False

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open_private_binary_write(self.path)
        self._write_header(0)
        self._fp.flush()

    def _build_header(self, data_bytes: int) -> bytes:
        byte_rate = self.sample_rate * self.channels * self.sample_width
        block_align = self.channels * self.sample_width
        bits_per_sample = self.sample_width * 8
        riff_size = 36 + data_bytes
        return struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            riff_size,
            b"WAVE",
            b"fmt ",
            16,
            1,  # PCM
            self.channels,
            self.sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            b"data",
            data_bytes,
        )

    def _write_header(self, data_bytes: int) -> None:
        pos = self._fp.tell()
        self._fp.seek(0)
        self._fp.write(self._build_header(data_bytes))
        if pos > self.HEADER_SIZE:
            self._fp.seek(pos)

    @property
    def total_samples(self) -> int:
        return self._bytes_written // (self.channels * self.sample_width)

    @property
    def duration_ms(self) -> int:
        return int(round(self.total_samples * 1000 / self.sample_rate))

    def write_pcm_bytes(self, pcm_bytes: bytes) -> None:
        if self._closed or not pcm_bytes:
            return
        # Ensure frame alignment
        frame_bytes = self.channels * self.sample_width
        usable = len(pcm_bytes) - (len(pcm_bytes) % frame_bytes)
        if usable <= 0:
            return
        self._fp.write(pcm_bytes[:usable])
        self._bytes_written += usable
        self._bytes_since_sync += usable
        if self._bytes_since_sync >= self._header_sync_bytes:
            self.sync_header()

    def write_int16(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        self.write_pcm_bytes(np.ascontiguousarray(samples, dtype="<i2").tobytes())

    def sync_header(self) -> None:
        if self._closed:
            return
        self._write_header(self._bytes_written)
        self._fp.flush()
        self._bytes_since_sync = 0

    def close(self) -> int:
        if not self._closed:
            try:
                self.sync_header()
                try:
                    os.fsync(self._fp.fileno())
                except OSError:
                    pass
            finally:
                try:
                    self._fp.close()
                finally:
                    self._closed = True
        return self.duration_ms


def repair_wav_file(path: Path) -> int:
    """Repair RIFF/data header sizes of an interrupted 44-byte-header PCM WAV.

    Returns total duration in milliseconds.
    """
    if not path.is_file():
        return 0
    file_size = path.stat().st_size
    if file_size < 44:
        return 0

    with path.open("r+b") as fp:
        header = fp.read(44)
        if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or header[36:40] != b"data":
            # Non-standard or already has trailing chunks; inspect data chunk safely
            fp.seek(12)
            sample_rate = SAMPLE_RATE
            block_align = 2
            data_size = 0
            while fp.tell() + 8 <= file_size:
                cid = fp.read(4)
                csize = struct.unpack("<I", fp.read(4))[0]
                if cid == b"fmt ":
                    fmt = fp.read(csize)
                    if len(fmt) >= 16:
                        _, _, sample_rate, _, block_align, _ = struct.unpack("<HHIIHH", fmt[:16])
                elif cid == b"data":
                    data_size = min(csize, file_size - fp.tell())
                    fp.seek(data_size, os.SEEK_CUR)
                else:
                    fp.seek(csize + (csize & 1), os.SEEK_CUR)
            samples = data_size // max(1, block_align)
            return int(round(samples * 1000 / max(1, sample_rate)))

        channels, sample_rate, _, block_align, _ = struct.unpack("<HIIHH", header[22:36])
        actual_data_bytes = file_size - 44
        actual_data_bytes -= actual_data_bytes % max(1, block_align)
        riff_size = 36 + actual_data_bytes
        fp.seek(4)
        fp.write(struct.pack("<I", riff_size))
        fp.seek(40)
        fp.write(struct.pack("<I", actual_data_bytes))
        fp.flush()

    samples = actual_data_bytes // max(1, block_align)
    return int(round(samples * 1000 / max(1, sample_rate)))


def build_cue_and_adtl_chunks(markers: list[WavCueMarker]) -> bytes:
    """Build standard RIFF 'cue ' and 'LIST'('adtl'/'labl') chunks for WAV markers."""
    if not markers:
        return b""

    # 1. 'cue ' chunk: 4-byte count + 24 bytes per cue point
    cue_body = bytearray()
    cue_body.extend(struct.pack("<I", len(markers)))
    for m in markers:
        cue_body.extend(
            struct.pack(
                "<II4sIII",
                m.cue_id,
                m.sample_offset,  # dwPosition
                b"data",  # fccChunk
                0,  # dwChunkStart
                0,  # dwBlockStart
                m.sample_offset,  # dwSampleOffset
            )
        )
    cue_chunk = b"cue " + struct.pack("<I", len(cue_body)) + bytes(cue_body)

    # 2. 'LIST' ('adtl') chunk containing 'labl' subchunks
    adtl_body = bytearray(b"adtl")
    for m in markers:
        label_bytes = m.label.encode("utf-8") + b"\x00"
        labl_payload = struct.pack("<I", m.cue_id) + label_bytes
        adtl_body.extend(b"labl")
        adtl_body.extend(struct.pack("<I", len(labl_payload)))
        adtl_body.extend(labl_payload)
        if len(labl_payload) % 2 == 1:
            adtl_body.append(0)  # RIFF word alignment

    list_chunk = b"LIST" + struct.pack("<I", len(adtl_body)) + bytes(adtl_body)
    return cue_chunk + list_chunk


WAV_EXPORT_CHUNK_BYTES = 256 * 1024  # 256 KiB streaming copy buffer


def write_wav_with_cue_markers(
    src_wav: Path,
    dst_wav: Path,
    markers: list[WavCueMarker],
    *,
    chunk_size: int = WAV_EXPORT_CHUNK_BYTES,
) -> Path:
    """Create a portable WAV copy with standard RIFF cue + LIST/adtl/labl markers embedded.

    Uses bounded chunked streaming I/O so long recordings are never loaded into memory.
    """
    if not src_wav.is_file():
        raise FileNotFoundError(f"录音文件不存在: {src_wav}")
    if dst_wav.is_symlink():
        raise ValueError(f"拒绝写入符号链接文件: {dst_wav.name}")

    copy_chunk = max(4096, int(chunk_size))

    with src_wav.open("rb") as src_fp:
        file_size = os.fstat(src_fp.fileno()).st_size
        if file_size < 44:
            raise ValueError("无效 WAV 文件格式")
        riff_hdr = src_fp.read(12)
        if len(riff_hdr) < 12 or riff_hdr[:4] != b"RIFF" or riff_hdr[8:12] != b"WAVE":
            raise ValueError("无效 WAV 文件格式")

        # Scan RIFF chunk headers without loading PCM audio data into memory
        pos = 12
        fmt_payload: bytes | None = None
        data_offset: int | None = None
        data_size = 0
        sample_rate = SAMPLE_RATE
        block_align = 2

        while pos + 8 <= file_size:
            src_fp.seek(pos)
            ch_hdr = src_fp.read(8)
            if len(ch_hdr) < 8:
                break
            cid = ch_hdr[:4]
            csize = struct.unpack("<I", ch_hdr[4:8])[0]
            payload_offset = pos + 8
            avail = max(0, file_size - payload_offset)
            actual_size = min(csize, avail)

            if cid == b"fmt ":
                if actual_size > 65536:
                    raise ValueError("WAV fmt 块异常过大")
                fmt_payload = src_fp.read(actual_size)
                if len(fmt_payload) >= 16:
                    _, _, sample_rate, _, block_align, _ = struct.unpack("<HHIIHH", fmt_payload[:16])
            elif cid == b"data":
                data_offset = payload_offset
                data_size = actual_size

            pos = payload_offset + csize + (csize & 1)

        if fmt_payload is None or data_offset is None:
            raise ValueError("WAV 文件缺少 fmt 或 data 块")

        fmt_chunk = (
            b"fmt "
            + struct.pack("<I", len(fmt_payload))
            + fmt_payload
            + (b"\x00" if len(fmt_payload) & 1 else b"")
        )
        total_samples = data_size // max(1, block_align)

        # Clamp marker offsets within valid audio sample range
        clamped: list[WavCueMarker] = []
        for idx, m in enumerate(markers, start=1):
            offset = max(0, min(total_samples, int(m.sample_offset)))
            clamped.append(WavCueMarker(cue_id=idx, sample_offset=offset, label=m.label))

        meta_chunks = build_cue_and_adtl_chunks(clamped)
        data_pad = data_size & 1
        riff_size = 4 + len(fmt_chunk) + 8 + data_size + data_pad + len(meta_chunks)
        if riff_size > 0xFFFFFFFF:
            raise ValueError("WAV 文件超过 RIFF 4GB 规范上限")

        dst_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dst_wav.parent / f".{dst_wav.name}.{uuid.uuid4().hex[:8]}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(tmp_path), flags, PRIVATE_FILE_MODE)
        try:
            try:
                os.fchmod(fd, PRIVATE_FILE_MODE)
            except OSError:
                pass
            with os.fdopen(fd, "wb") as dst_fp:
                dst_fp.write(b"RIFF" + struct.pack("<I", riff_size) + b"WAVE")
                dst_fp.write(fmt_chunk)
                dst_fp.write(b"data" + struct.pack("<I", data_size))

                src_fp.seek(data_offset)
                remaining = data_size
                while remaining > 0:
                    buf = src_fp.read(min(copy_chunk, remaining))
                    if not buf:
                        raise IOError("读取源 WAV 音频数据时提前到达文件末尾")
                    dst_fp.write(buf)
                    remaining -= len(buf)

                if data_pad:
                    dst_fp.write(b"\x00")
                if meta_chunks:
                    dst_fp.write(meta_chunks)
                dst_fp.flush()
            os.replace(tmp_path, dst_wav)
        except Exception:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise

    return dst_wav


def parse_wav_cue_markers(wav_path: Path) -> tuple[int, int, list[WavCueMarker]]:
    """Independently parse WAV sample_rate, duration_ms, and embedded RIFF cue/labl markers.

    Streams over the WAV structure without loading the audio data chunk into memory.
    """
    with wav_path.open("rb") as fp:
        file_size = os.fstat(fp.fileno()).st_size
        if file_size < 12:
            raise ValueError("不是有效的 RIFF WAVE 文件")
        hdr = fp.read(12)
        if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
            raise ValueError("不是有效的 RIFF WAVE 文件")

        pos = 12
        sample_rate = SAMPLE_RATE
        block_align = 2
        data_bytes = 0
        cue_offsets: dict[int, int] = {}
        cue_order: list[int] = []
        labels: dict[int, str] = {}

        while pos + 8 <= file_size:
            fp.seek(pos)
            ch_hdr = fp.read(8)
            if len(ch_hdr) < 8:
                break
            cid = ch_hdr[:4]
            csize = struct.unpack("<I", ch_hdr[4:8])[0]
            payload_offset = pos + 8
            actual_size = min(csize, max(0, file_size - payload_offset))
            pos = payload_offset + csize + (csize & 1)

            if cid == b"fmt " and actual_size >= 16:
                payload = fp.read(min(actual_size, 65536))
                _, _, sample_rate, _, block_align, _ = struct.unpack("<HHIIHH", payload[:16])
            elif cid == b"data":
                data_bytes = actual_size
            elif cid == b"cue " and actual_size >= 4:
                payload = fp.read(actual_size)
                count = struct.unpack("<I", payload[:4])[0]
                offset = 4
                for _ in range(count):
                    if offset + 24 > len(payload):
                        break
                    cue_id, _dw_pos, _fcc, _cs, _bs, sample_offset = struct.unpack(
                        "<II4sIII", payload[offset : offset + 24]
                    )
                    cue_offsets[cue_id] = sample_offset
                    cue_order.append(cue_id)
                    offset += 24
            elif cid == b"LIST" and actual_size >= 4:
                list_type = fp.read(4)
                if list_type == b"adtl":
                    payload = list_type + fp.read(actual_size - 4)
                    subpos = 4
                    while subpos + 8 <= len(payload):
                        scid = payload[subpos : subpos + 4]
                        scsize = struct.unpack("<I", payload[subpos + 4 : subpos + 8])[0]
                        spayload = payload[subpos + 8 : subpos + 8 + scsize]
                        subpos += 8 + scsize + (scsize & 1)
                        if scid == b"labl" and len(spayload) >= 4:
                            cue_id = struct.unpack("<I", spayload[:4])[0]
                            text = spayload[4:].rstrip(b"\x00").decode("utf-8", errors="replace")
                            labels[cue_id] = text

    total_samples = data_bytes // max(1, block_align)
    duration_ms = int(round(total_samples * 1000 / max(1, sample_rate)))
    markers = [
        WavCueMarker(cue_id=cid, sample_offset=cue_offsets[cid], label=labels.get(cid, ""))
        for cid in cue_order
    ]
    return sample_rate, duration_ms, markers

"""Public Bilibili live room resolver and audio-only ffmpeg capture (no cookies, no shell)."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from tingbiao.security import BILIBILI_ROOM_ID_RE, parse_bilibili_room_input

logger = logging.getLogger("tingbiao.bilibili")

FFMPEG_PROTOCOL_WHITELIST = "http,https,tcp,tls,crypto"


def validate_stream_url(stream_url: str) -> str:
    """Validate an extracted playback URL so ffmpeg can only open HTTP(S) streams."""
    cleaned = (stream_url or "").strip()
    if not cleaned:
        raise ValueError("播放流地址不能为空")
    if cleaned.startswith("-"):
        raise ValueError("非法播放流地址格式")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise ValueError("播放流地址包含非法控制字符")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("仅允许 http/https 播放流地址，拒绝本地文件或其他协议")
    if not parsed.hostname:
        raise ValueError("播放流地址缺少有效主机名")
    if parsed.username or parsed.password:
        raise ValueError("播放流地址不能包含认证凭据")
    return cleaned

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
BILIBILI_HEADERS = {
    "User-Agent": USER_AGENT,
    "Referer": "https://live.bilibili.com/",
    "Origin": "https://live.bilibili.com",
}


@dataclass(frozen=True)
class BilibiliRoomInfo:
    input_room_id: str
    room_id: str
    short_id: int
    uid: int
    title: str
    uname: str
    area_name: str
    live_status: int  # 0=未开播, 1=直播中, 2=轮播中
    public_url: str
    playable: bool
    status_text: str
    next_step: str
    stream_url: str | None = None

    def to_dict(self, *, include_stream_url: bool = False) -> dict[str, Any]:
        d = {
            "input_room_id": self.input_room_id,
            "room_id": self.room_id,
            "short_id": self.short_id,
            "uid": self.uid,
            "title": self.title,
            "uname": self.uname,
            "area_name": self.area_name,
            "live_status": self.live_status,
            "public_url": self.public_url,
            "playable": self.playable,
            "status_text": self.status_text,
            "next_step": self.next_step,
        }
        if include_stream_url:
            d["stream_url"] = self.stream_url
        return d


async def _fetch_stream_url_from_api(client: httpx.AsyncClient, room_id: str) -> str | None:
    """Query public Bilibili getRoomPlayInfo API without cookies."""
    url = "https://api.live.bilibili.com/xlive/web-room/v2/index/getRoomPlayInfo"
    params = {
        "room_id": room_id,
        "protocol": "0,1",
        "format": "0,1,2",
        "codec": "0,1",
        "qn": "0",
        "platform": "web",
        "ptype": "8",
        "dolby": "5",
        "panorama": "1",
    }
    try:
        resp = await client.get(url, params=params, headers=BILIBILI_HEADERS)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if data.get("code") != 0:
            return None
        playurl = (data.get("data") or {}).get("playurl_info", {}).get("playurl", {})
        streams = playurl.get("stream") or []

        # Prefer http_stream (flv) or http_hls (fmp4/ts) lowest-bandwidth audio-capable stream
        candidates: list[tuple[int, str]] = []
        for s in streams:
            proto = s.get("protocol_name", "")
            for fmt in s.get("format") or []:
                fmt_name = fmt.get("format_name", "")
                for codec in fmt.get("codec") or []:
                    base_url = codec.get("base_url") or ""
                    url_infos = codec.get("url_info") or []
                    if not base_url or not url_infos:
                        continue
                    for ui in url_infos:
                        host = ui.get("host") or ""
                        extra = ui.get("extra") or ""
                        full = f"{host}{base_url}{extra}"
                        try:
                            full = validate_stream_url(full)
                        except ValueError:
                            continue
                        # Priority: flv (0) > ts hls (1) > fmp4 hls (2)
                        if proto == "http_stream" and fmt_name == "flv":
                            prio = 0
                        elif fmt_name == "ts":
                            prio = 1
                        else:
                            prio = 2
                        candidates.append((prio, full))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]
    except Exception as exc:
        logger.debug("Bilibili getRoomPlayInfo failed: %s", exc)
    return None


async def _fetch_stream_url_via_ytdlp(public_url: str, timeout: float = 12.0) -> str | None:
    """Fallback to public yt-dlp URL extraction without cookies, local config, or shell interpolation."""
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            "yt-dlp",
            "--ignore-config",
            "--no-cookies-from-browser",
            "--no-plugin-dirs",
            "--no-cookies",
            "--no-playlist",
            "--no-warnings",
            "--get-url",
            public_url,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        stdout, _stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        if proc.returncode == 0 and stdout:
            for line in stdout.decode("utf-8", errors="ignore").splitlines():
                line = line.strip()
                try:
                    return validate_stream_url(line)
                except ValueError:
                    continue
    except (asyncio.TimeoutError, TimeoutError):
        logger.debug("yt-dlp fallback timed out after %.1fs", timeout)
    except asyncio.CancelledError:
        logger.debug("yt-dlp fallback cancelled")
        raise
    except Exception as exc:
        logger.debug("yt-dlp fallback failed: %s", exc)
    finally:
        if proc is not None and proc.returncode is None:
            await terminate_process_group(proc)
    return None


async def resolve_bilibili_room(
    raw_input: str,
    *,
    fetch_stream: bool = True,
    timeout: float = 10.0,
) -> BilibiliRoomInfo:
    """Resolve a public Bilibili live room number or URL (no cookies, no auth bypass)."""
    input_room_id, canonical_url = parse_bilibili_room_input(raw_input)

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        # Step 1: room_init handles short room IDs -> real room_id
        try:
            init_resp = await client.get(
                "https://api.live.bilibili.com/room/v1/Room/room_init",
                params={"id": input_room_id},
                headers=BILIBILI_HEADERS,
            )
            init_resp.raise_for_status()
            init_json = init_resp.json()
        except httpx.TimeoutException as exc:
            raise RuntimeError("连接 B 站接口超时，请检查网络后重试，或改用 Chrome 标签页音频采集。") from exc
        except Exception as exc:
            raise RuntimeError(f"无法连接 B 站公开接口（{exc}），请检查网络或改用 Chrome 标签页音频。") from exc

        if init_json.get("code") != 0 or not init_json.get("data"):
            msg = init_json.get("msg") or init_json.get("message") or "房间不存在或受访问限制"
            raise ValueError(f"无法解析该 B 站直播间（{msg}）。请核对房间号，或改用 Chrome 标签页音频。")

        init_data = init_json["data"]
        real_room_id = str(init_data.get("room_id") or input_room_id)
        if not BILIBILI_ROOM_ID_RE.fullmatch(real_room_id) or real_room_id.startswith("0"):
            raise ValueError("B 站返回的房间号无效")
        short_id = int(init_data.get("short_id") or 0)
        uid = int(init_data.get("uid") or 0)
        live_status = int(init_data.get("live_status") or 0)
        is_hidden = bool(init_data.get("is_hidden"))
        is_locked = bool(init_data.get("is_locked"))
        encrypted = bool(init_data.get("encrypted"))
        public_url = f"https://live.bilibili.com/{real_room_id}"

        title = f"B 站直播间 {real_room_id}"
        area_name = ""
        uname = ""

        # Step 2: Room/get_info for title & area
        try:
            info_resp = await client.get(
                "https://api.live.bilibili.com/room/v1/Room/get_info",
                params={"room_id": real_room_id},
                headers=BILIBILI_HEADERS,
            )
            if info_resp.status_code == 200:
                info_json = info_resp.json()
                if info_json.get("code") == 0 and info_json.get("data"):
                    d = info_json["data"]
                    if str(d.get("room_id") or real_room_id) != real_room_id:
                        raise ValueError("直播间信息与房间号不匹配")
                    if uid and int(d.get("uid") or uid) != uid:
                        raise ValueError("主播信息与直播间不匹配")
                    title = str(d.get("title") or title).strip()
                    area_name = str(d.get("area_name") or "").strip()
                    live_status = int(d.get("live_status", live_status))
                    uid = int(d.get("uid", uid))
        except Exception:
            pass

        # Step 3: Anchor username (optional best-effort)
        if uid > 0:
            try:
                user_resp = await client.get(
                    "https://api.live.bilibili.com/live_user/v1/Master/info",
                    params={"uid": str(uid)},
                    headers=BILIBILI_HEADERS,
                )
                if user_resp.status_code == 200:
                    uj = user_resp.json()
                    if uj.get("code") == 0:
                        info = (uj.get("data") or {}).get("info") or {}
                        if int(info.get("uid") or uid) == uid:
                            uname = str(info.get("uname") or "").strip()
            except Exception:
                pass

        if is_locked or is_hidden or encrypted:
            return BilibiliRoomInfo(
                input_room_id=input_room_id,
                room_id=real_room_id,
                short_id=short_id,
                uid=uid,
                title=title,
                uname=uname,
                area_name=area_name,
                live_status=live_status,
                public_url=public_url,
                playable=False,
                status_text="直播间受限或已锁定",
                next_step="本工具不绕过加密或鉴权。若你本人有权在浏览器收看，请切换至「Chrome 标签页音频」。",
            )

        if live_status != 1:
            st = "轮播中（非实时直播）" if live_status == 2 else "未开播"
            return BilibiliRoomInfo(
                input_room_id=input_room_id,
                room_id=real_room_id,
                short_id=short_id,
                uid=uid,
                title=title,
                uname=uname,
                area_name=area_name,
                live_status=live_status,
                public_url=public_url,
                playable=False,
                status_text=st,
                next_step="请等待主播开播后重新解析，或更换正在直播的房间号。",
            )

        stream_url: str | None = None
        if fetch_stream:
            stream_url = await _fetch_stream_url_from_api(client, real_room_id)
            if not stream_url:
                stream_url = await _fetch_stream_url_via_ytdlp(public_url)

        if fetch_stream and not stream_url:
            return BilibiliRoomInfo(
                input_room_id=input_room_id,
                room_id=real_room_id,
                short_id=short_id,
                uid=uid,
                title=title,
                uname=uname,
                area_name=area_name,
                live_status=live_status,
                public_url=public_url,
                playable=False,
                status_text="暂未获取到公开音频流",
                next_step="该房间可能需要登录或受限于公开流。请改用「Chrome 标签页音频」在浏览器中收听。",
            )

        return BilibiliRoomInfo(
            input_room_id=input_room_id,
            room_id=real_room_id,
            short_id=short_id,
            uid=uid,
            title=title,
            uname=uname,
            area_name=area_name,
            live_status=live_status,
            public_url=public_url,
            playable=True,
            status_text="正在直播 · 公开音频流已就绪",
            next_step="点击「开始收听」即可边听边记。",
            stream_url=stream_url,
        )


async def spawn_ffmpeg_audio_stream(stream_url: str, rw_timeout_us: int = 15_000_000) -> asyncio.subprocess.Process:
    """Spawn ffmpeg to decode audio ONLY into 16kHz mono s16le PCM stdout.

    Uses direct argv exec (NO shell interpolation), restricts input protocols to
    network HTTP(S)/TCP/TLS/crypto so untrusted URLs or playlists cannot jump to
    local files, discards stderr to DEVNULL so unread pipe buffers never stall
    ffmpeg, and starts its own process group for clean teardown.
    """
    safe_url = validate_stream_url(stream_url)
    headers_arg = "Referer: https://live.bilibili.com/\r\nOrigin: https://live.bilibili.com\r\n"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-protocol_whitelist",
        FFMPEG_PROTOCOL_WHITELIST,
        "-user_agent",
        USER_AGENT,
        "-headers",
        headers_arg,
        "-rw_timeout",
        str(rw_timeout_us),
        "-i",
        safe_url,
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    return await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )


def _signal_process_group(proc: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    """Send a signal to a subprocess's process group, falling back to the process itself."""
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()
        except ProcessLookupError:
            pass


async def terminate_process_group(proc: asyncio.subprocess.Process | None, grace_sec: float = 2.0) -> None:
    """Gracefully terminate a subprocess and its entire process group, reaping it cleanly."""
    if proc is None:
        return
    if proc.returncode is not None:
        return
    _signal_process_group(proc, signal.SIGTERM)

    try:
        await asyncio.wait_for(proc.wait(), timeout=grace_sec)
        return
    except (asyncio.TimeoutError, TimeoutError):
        pass
    except asyncio.CancelledError:
        _signal_process_group(proc, signal.SIGKILL)
        raise

    _signal_process_group(proc, signal.SIGKILL)
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.0)
    except Exception:
        pass

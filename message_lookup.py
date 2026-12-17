"""近期群消息缓存与原消息摘要反查。"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import html
import re
import time
from typing import Any, Callable, Mapping

from .emoji_codec import QQ_FACE_DESCRIPTIONS

_CQ_TAG_RE = re.compile(r"\[CQ:([a-zA-Z0-9_]+)((?:,[^\]=]+=[^\]]*)?)\]")
_CQ_PARAM_RE = re.compile(r",([a-zA-Z0-9_]+)=([^,\]]*)")


@dataclass(frozen=True)
class CachedMessageSummary:
    """原消息摘要。"""

    message_id: str
    sender_id: str
    sender_name: str
    summary: str
    is_self: bool
    group_id: str
    cached_at: float


def truncate_summary(text: str, limit: int = 48) -> str:
    """压缩空白并截断过长摘要，保持通知和上下文紧凑。"""
    compact = re.sub(r"\s+", " ", str(text or "")).strip()
    if not compact:
        return ""
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def _clean_cq_code(raw_text: str) -> str:
    """将 NapCat CQ 码字符串清洗为可读摘要。"""
    if not raw_text:
        return ""

    def _replace(match: re.Match[str]) -> str:
        cq_type = match.group(1).lower()
        params_raw = match.group(2) or ""
        params = dict(_CQ_PARAM_RE.findall(params_raw))
        if cq_type == "image":
            summary = html.unescape(params.get("summary", "")).strip()
            sub_type = params.get("sub_type") or params.get("subType") or ""
            if summary:
                return summary if summary.startswith("[") else f"[图片:{summary}]"
            return "[表情包]" if str(sub_type) == "1" else "[图片]"
        if cq_type == "mface":
            summary = html.unescape(params.get("summary", "")).strip()
            return f"[表情包:{summary}]" if summary else "[表情包]"
        if cq_type == "face":
            face_id = params.get("id", "").strip()
            name = QQ_FACE_DESCRIPTIONS.get(face_id, face_id or "表情")
            return f"[{name}]"
        if cq_type == "at":
            qq = params.get("qq", "").strip()
            return "@全体成员" if qq == "all" else f"@{params.get(name) or qq}"
        if cq_type == "reply":
            return ""
        if cq_type == "forward":
            return "[合并转发]"
        if cq_type == "record":
            return "[语音]"
        if cq_type == "video":
            return "[视频]"
        return f"[{cq_type}]"

    cleaned = _CQ_TAG_RE.sub(_replace, raw_text)
    return html.unescape(cleaned).strip()


def summarize_onebot_payload(payload: Mapping[str, Any]) -> tuple[str, str, str]:
    """从 NapCat get_msg 返回字典提取 (sender_id, sender_name, summary)。"""
    sender = payload.get("sender")
    sender_id = ""
    sender_name = ""
    if isinstance(sender, Mapping):
        sender_id = str(sender.get("user_id") or "").strip()
        sender_name = str(sender.get("card") or sender.get("nickname") or "").strip()
    if not sender_id:
        sender_id = str(payload.get("user_id") or "").strip()
    if not sender_name:
        sender_name = "群友"

    parts: list[str] = []
    segments = payload.get("message")
    if isinstance(segments, list):
        for seg in segments:
            if not isinstance(seg, Mapping):
                continue
            seg_type = str(seg.get("type") or "").lower()
            data = seg.get("data")
            if not isinstance(data, Mapping):
                data = {}
            if seg_type == "text":
                txt = str(data.get("text") or "")
                if txt:
                    parts.append(txt)
            elif seg_type == "image":
                summary = str(data.get("summary") or "").strip()
                sub_type = str(data.get("sub_type") or data.get("subType") or "")
                if summary:
                    parts.append(summary if summary.startswith("[") else f"[图片:{summary}]")
                else:
                    parts.append("[表情包]" if sub_type == "1" else "[图片]")
            elif seg_type == "mface":
                summary = str(data.get("summary") or "").strip()
                parts.append(f"[表情包:{summary}]" if summary else "[表情包]")
            elif seg_type == "face":
                face_id = str(data.get("id") or "").strip()
                parts.append(f"[{QQ_FACE_DESCRIPTIONS.get(face_id, face_id or 表情)}]")
            elif seg_type == "at":
                qq = str(data.get("qq") or "").strip()
                parts.append("@全体成员" if qq == "all" else f"@{data.get(name) or qq}")
            elif seg_type == "forward":
                parts.append("[合并转发]")
            elif seg_type == "record":
                parts.append("[语音]")
            elif seg_type == "video":
                parts.append("[视频]")
    summary = truncate_summary("".join(parts))
    if not summary:
        raw_message = payload.get("raw_message")
        if isinstance(raw_message, str):
            summary = truncate_summary(_clean_cq_code(raw_message))
    return sender_id, sender_name, summary


def summarize_session_message(message: Mapping[str, Any]) -> tuple[str, str, str]:
    """从 SessionMessage 字典提取 (sender_id, sender_name, summary)。"""
    info = message.get("message_info")
    user_info = info.get("user_info") if isinstance(info, Mapping) else {}
    if not isinstance(user_info, Mapping):
        user_info = {}
    sender_id = str(user_info.get("user_id") or message.get("user_id") or "").strip()
    sender_name = str(
        user_info.get("user_cardname") or user_info.get("user_nickname") or "群友"
    ).strip()

    plain = str(message.get("processed_plain_text") or "").strip()
    if plain:
        return sender_id, sender_name, truncate_summary(plain)

    parts: list[str] = []
    raw_segments = message.get("raw_message")
    if isinstance(raw_segments, list):
        for seg in raw_segments:
            if not isinstance(seg, Mapping):
                continue
            seg_type = str(seg.get("type") or "").lower()
            data = seg.get("data")
            if seg_type == "text" and isinstance(data, str):
                parts.append(data)
            elif seg_type == "emoji":
                desc = str(data or "").strip() if isinstance(data, str) else ""
                parts.append(f"[表情包: {desc}]" if desc else "[表情包]")
            elif seg_type == "image":
                desc = str(data or "").strip() if isinstance(data, str) else ""
                parts.append(f"[图片: {desc}]" if desc else "[图片]")
            elif seg_type == "at" and isinstance(data, Mapping):
                target = (
                    data.get("target_user_cardname")
                    or data.get("target_user_nickname")
                    or data.get("target_user_id")
                    or ""
                )
                if target:
                    parts.append(f"@{target}")
            elif seg_type == "voice":
                parts.append("[语音]")
            elif seg_type == "file":
                parts.append("[文件]")
            elif seg_type == "forward":
                parts.append("[合并转发]")
    return sender_id, sender_name, truncate_summary("".join(parts))


def extract_group_id(message: Mapping[str, Any]) -> str:
    """从 SessionMessage 字典提取 group_id。"""
    info = message.get("message_info")
    if isinstance(info, Mapping):
        group_info = info.get("group_info")
        if isinstance(group_info, Mapping):
            gid = str(group_info.get("group_id") or "").strip()
            if gid:
                return gid
    return str(message.get("group_id") or "").strip()


def extract_bot_id(message: Mapping[str, Any], fallback_bot_id: str = "") -> str:
    """从入站 SessionMessage 字典提取当前机器人账号 ID。"""
    account_id = str(message.get("account_id") or "").strip()
    if account_id:
        return account_id
    return fallback_bot_id.strip()


class MessageLookupService:
    """近期消息内存缓存与原消息反查器。"""

    def __init__(self, *, max_entries: int = 1200) -> None:
        self._max_entries = max(100, int(max_entries))
        self._cache: OrderedDict[str, CachedMessageSummary] = OrderedDict()

    def clear(self) -> None:
        self._cache.clear()

    def record_session_message(
        self,
        message: Mapping[str, Any],
        *,
        bot_id: str = "",
    ) -> CachedMessageSummary | None:
        """缓存普通入站消息摘要（跳过通知消息，不存二进制数据）。"""
        if message.get("is_notify"):
            return None
        msg_id = str(message.get("message_id") or "").strip()
        if not msg_id or msg_id.startswith("qq-notice-"):
            return None

        sender_id, sender_name, summary = summarize_session_message(message)
        if not summary:
            return None
        effective_bot_id = extract_bot_id(message, bot_id)
        is_self = bool(sender_id and effective_bot_id and sender_id == effective_bot_id)
        item = CachedMessageSummary(
            message_id=msg_id,
            sender_id=sender_id,
            sender_name=sender_name,
            summary=summary,
            is_self=is_self,
            group_id=extract_group_id(message),
            cached_at=time.time(),
        )
        self._put(item)
        return item

    def get_cached(self, message_id: str) -> CachedMessageSummary | None:
        key = str(message_id or "").strip()
        if not key:
            return None
        item = self._cache.get(key)
        if item is not None:
            self._cache.move_to_end(key)
        return item

    def _put(self, item: CachedMessageSummary) -> None:
        self._cache[item.message_id] = item
        self._cache.move_to_end(item.message_id)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)

    async def resolve_target_summary(
        self,
        *,
        ctx: Any,
        adapter_api_resolver: Callable[[str], str],
        message_id: str,
        stream_id: str = "",
        group_id: str = "",
        bot_id: str = "",
        timeout_seconds: float = 2.5,
    ) -> CachedMessageSummary | None:
        """按「内存缓存 -> 本地数据库 -> NapCat get_msg」顺序反查原消息摘要。"""
        clean_id = str(message_id or "").strip()
        if not clean_id:
            return None

        cached = self.get_cached(clean_id)
        if cached is not None:
            return cached

        # 2. 查本地消息库（支持历史入库消息）
        try:
            resp = await asyncio.wait_for(
                ctx.message.get_by_id(message_id=clean_id, chat_id=stream_id),
                timeout=timeout_seconds,
            )
            if isinstance(resp, Mapping) and resp.get("success") is True:
                msg_dict = resp.get("message")
                if isinstance(msg_dict, Mapping):
                    sender_id, sender_name, summary = summarize_session_message(msg_dict)
                    if summary:
                        item = CachedMessageSummary(
                            message_id=clean_id,
                            sender_id=sender_id,
                            sender_name=sender_name,
                            summary=summary,
                            is_self=bool(sender_id and bot_id and sender_id == bot_id),
                            group_id=group_id or extract_group_id(msg_dict),
                            cached_at=time.time(),
                        )
                        self._put(item)
                        return item
        except Exception:
            ctx.logger.debug("message.get_by_id 反查失败 msg_id=%s", clean_id, exc_info=True)

        # 3. 调适配器 get_msg（支持尚未入库或更早之前发送的消息）
        try:
            api_msg_id: int | str = int(clean_id) if clean_id.lstrip("-").isdigit() else clean_id
            raw_resp = await asyncio.wait_for(
                ctx.api.call(adapter_api_resolver("adapter.napcat.message.get_msg"), message_id=api_msg_id),
                timeout=timeout_seconds,
            )
            if isinstance(raw_resp, Mapping) and raw_resp.get("success") is not False:
                payload = raw_resp.get("data") if isinstance(raw_resp.get("data"), Mapping) else raw_resp
                if isinstance(payload, Mapping):
                    sender_id, sender_name, summary = summarize_onebot_payload(payload)
                    if summary:
                        item = CachedMessageSummary(
                            message_id=clean_id,
                            sender_id=sender_id,
                            sender_name=sender_name,
                            summary=summary,
                            is_self=bool(sender_id and bot_id and sender_id == bot_id),
                            group_id=group_id,
                            cached_at=time.time(),
                        )
                        self._put(item)
                        return item
        except Exception:
            ctx.logger.debug("adapter get_msg 反查失败 msg_id=%s", clean_id, exc_info=True)

        return None

    @staticmethod
    def format_target_description(
        item: CachedMessageSummary | None,
        *,
        bot_name: str = "麦麦",
    ) -> str:
        """格式化原消息归属和内容摘要。"""
        if item is None or not item.summary:
            return ""
        self_name = bot_name.strip() or "麦麦"
        owner = self_name if item.is_self else (item.sender_name or "群友")
        return f"{owner} 的消息「{item.summary}」"

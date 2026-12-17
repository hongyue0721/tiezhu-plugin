"""近期群消息缓存与原消息摘要反查。"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import html
import re
import time
from typing import Any, Callable, Mapping, Sequence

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


@dataclass(frozen=True)
class TargetGroupCheckResult:
    """目标消息所属群归属校验与摘要结果。"""

    verified: bool
    summary: CachedMessageSummary | None
    reason: str = ""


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
            at_name = html.unescape(params.get("name", "")).strip()
            return "@全体成员" if qq == "all" else f"@{at_name or qq}"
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
                parts.append(f"[{QQ_FACE_DESCRIPTIONS.get(face_id, face_id or '表情')}]")
            elif seg_type == "at":
                qq = str(data.get("qq") or "").strip()
                at_name = str(data.get("name") or "").strip()
                parts.append("@全体成员" if qq == "all" else f"@{at_name or qq}")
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
            if gid and gid != "0":
                return gid
    gid = str(message.get("group_id") or "").strip()
    return "" if gid == "0" else gid


def extract_onebot_group_id(payload: Mapping[str, Any]) -> str:
    """从 NapCat get_msg 返回字典提取群号；非群聊消息返回空字符串。"""
    msg_type = str(payload.get("message_type") or "").strip().lower()
    if msg_type and msg_type != "group":
        return ""
    gid = str(payload.get("group_id") or "").strip()
    return "" if gid == "0" else gid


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

    @staticmethod
    def _matches_scope(
        msg_dict: Mapping[str, Any],
        *,
        group_id: str,
        stream_id: str,
    ) -> tuple[bool, bool, str]:
        """校验 SessionMessage 是否不冲突且可确认为目标群，返回 (无冲突, 已确认归属, 提取群号)。"""
        msg_gid = extract_group_id(msg_dict)
        msg_sid = str(msg_dict.get("session_id") or "").strip()
        if (group_id and msg_gid and msg_gid != group_id) or (stream_id and msg_sid and msg_sid != stream_id):
            return False, False, msg_gid
        confirmed = bool(group_id and (msg_gid == group_id or (not msg_gid and stream_id and msg_sid == stream_id)))
        return True, confirmed, msg_gid

    @staticmethod
    def _build_session_item(
        msg_dict: Mapping[str, Any],
        *,
        message_id: str,
        group_id: str,
        bot_id: str,
    ) -> CachedMessageSummary:
        sender_id, sender_name, summary = summarize_session_message(msg_dict)
        return CachedMessageSummary(
            message_id=message_id,
            sender_id=sender_id,
            sender_name=sender_name,
            summary=summary,
            is_self=bool(sender_id and bot_id and sender_id == bot_id),
            group_id=group_id,
            cached_at=time.time(),
        )

    async def _fetch_db_message(
        self,
        *,
        ctx: Any,
        message_id: str,
        stream_id: str,
        timeout_seconds: float,
    ) -> Mapping[str, Any] | None:
        try:
            resp = await asyncio.wait_for(
                ctx.message.get_by_id(message_id=message_id, chat_id=stream_id),
                timeout=timeout_seconds,
            )
            if isinstance(resp, Mapping) and resp.get("success") is True:
                msg_dict = resp.get("message")
                if isinstance(msg_dict, Mapping):
                    return msg_dict
        except Exception:
            ctx.logger.debug("message.get_by_id 反查失败 msg_id=%s", message_id, exc_info=True)
        return None

    async def _fetch_onebot_payload(
        self,
        *,
        ctx: Any,
        adapter_api_resolver: Callable[[str], str],
        message_id: str,
        timeout_seconds: float,
    ) -> Mapping[str, Any] | None:
        try:
            api_msg_id: int | str = int(message_id) if message_id.lstrip("-").isdigit() else message_id
            raw_resp = await asyncio.wait_for(
                ctx.api.call(adapter_api_resolver("adapter.napcat.message.get_msg"), message_id=api_msg_id),
                timeout=timeout_seconds,
            )
            if isinstance(raw_resp, Mapping) and raw_resp.get("success") is not False:
                payload = raw_resp.get("data") if isinstance(raw_resp.get("data"), Mapping) else raw_resp
                if isinstance(payload, Mapping):
                    return payload
        except Exception:
            ctx.logger.debug("adapter get_msg 反查失败 msg_id=%s", message_id, exc_info=True)
        return None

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
            if group_id and cached.group_id and cached.group_id != group_id:
                return None
            return cached

        # 2. 查本地消息库（支持历史入库消息）
        msg_dict = await self._fetch_db_message(
            ctx=ctx,
            message_id=clean_id,
            stream_id=stream_id,
            timeout_seconds=timeout_seconds,
        )
        if msg_dict is not None:
            no_conflict, _, msg_gid = self._matches_scope(msg_dict, group_id=group_id, stream_id=stream_id)
            if not no_conflict:
                return None
            item = self._build_session_item(
                msg_dict,
                message_id=clean_id,
                group_id=msg_gid or group_id,
                bot_id=bot_id,
            )
            if item.summary:
                self._put(item)
                return item

        # 3. 调适配器 get_msg（支持尚未入库或更早之前发送的消息）
        payload = await self._fetch_onebot_payload(
            ctx=ctx,
            adapter_api_resolver=adapter_api_resolver,
            message_id=clean_id,
            timeout_seconds=timeout_seconds,
        )
        if payload is not None:
            msg_type = str(payload.get("message_type") or "").strip().lower()
            payload_gid = extract_onebot_group_id(payload)
            if (msg_type and msg_type != "group" and group_id) or (group_id and payload_gid and payload_gid != group_id):
                return None
            sender_id, sender_name, summary = summarize_onebot_payload(payload)
            if summary:
                item = CachedMessageSummary(
                    message_id=clean_id,
                    sender_id=sender_id,
                    sender_name=sender_name,
                    summary=summary,
                    is_self=bool(sender_id and bot_id and sender_id == bot_id),
                    group_id=payload_gid or group_id,
                    cached_at=time.time(),
                )
                self._put(item)
                return item

        return None

    def _verify_session_candidate(
        self,
        msg_dict: Mapping[str, Any],
        *,
        message_id: str,
        group_id: str,
        stream_id: str,
        bot_id: str,
    ) -> TargetGroupCheckResult | None:
        """核对单条 SessionMessage 是否归属目标群；冲突或通知消息返回失败结果，未定则返回 None。"""
        no_conflict, confirmed, msg_gid = self._matches_scope(
            msg_dict, group_id=group_id, stream_id=stream_id
        )
        if not no_conflict:
            return TargetGroupCheckResult(False, None, "目标消息不属于当前群聊，已拒绝贴 ㊗")
        if not confirmed:
            return None
        if msg_dict.get("is_notify") or message_id.startswith("qq-notice-"):
            return TargetGroupCheckResult(False, None, "不能对系统通知消息贴 ㊗")
        item = self._build_session_item(
            msg_dict,
            message_id=message_id,
            group_id=msg_gid or group_id,
            bot_id=bot_id,
        )
        if item.summary:
            self._put(item)
        return TargetGroupCheckResult(True, item, "")

    async def verify_group_target(
        self,
        *,
        ctx: Any,
        adapter_api_resolver: Callable[[str], str],
        message_id: str,
        group_id: str,
        stream_id: str = "",
        recent_messages: Sequence[Mapping[str, Any]] = (),
        bot_id: str = "",
        timeout_seconds: float = 2.5,
    ) -> TargetGroupCheckResult:
        """严格校验指定消息 ID 属于当前群聊，拒绝跨群读取或缓存回显。"""
        clean_id = str(message_id or "").strip()
        clean_gid = str(group_id or "").strip()
        clean_sid = str(stream_id or "").strip()
        if not clean_id or not clean_gid:
            return TargetGroupCheckResult(False, None, "缺少目标消息或当前群信息，无法贴 ㊗")

        # 1. 优先核对当前群近期消息列表
        for raw_item in reversed(recent_messages):
            if str(raw_item.get("message_id") or "").strip() != clean_id:
                continue
            verdict = self._verify_session_candidate(
                raw_item,
                message_id=clean_id,
                group_id=clean_gid,
                stream_id=clean_sid,
                bot_id=bot_id,
            )
            if verdict is not None:
                return verdict
            break

        # 2. 命中全局缓存时必须严格校验 group_id 一致，不一致则立即拒绝且不回显摘要
        cached = self.get_cached(clean_id)
        if cached is not None:
            if not cached.group_id or cached.group_id != clean_gid:
                return TargetGroupCheckResult(False, None, "目标消息不属于当前群聊，已拒绝贴 ㊗")
            return TargetGroupCheckResult(True, cached, "")

        # 3. 查本地消息库确认所属群与会话
        msg_dict = await self._fetch_db_message(
            ctx=ctx,
            message_id=clean_id,
            stream_id=clean_sid,
            timeout_seconds=timeout_seconds,
        )
        if msg_dict is not None:
            verdict = self._verify_session_candidate(
                msg_dict,
                message_id=clean_id,
                group_id=clean_gid,
                stream_id=clean_sid,
                bot_id=bot_id,
            )
            if verdict is not None:
                return verdict

        # 4. 兜底调用适配器 get_msg：先核对真实 group_id，不通过则不提取摘要
        payload = await self._fetch_onebot_payload(
            ctx=ctx,
            adapter_api_resolver=adapter_api_resolver,
            message_id=clean_id,
            timeout_seconds=timeout_seconds,
        )
        if payload is None:
            return TargetGroupCheckResult(False, None, "未确认目标消息属于当前群聊，已拒绝贴 ㊗")
        msg_type = str(payload.get("message_type") or "").strip().lower()
        payload_gid = extract_onebot_group_id(payload)
        if (msg_type and msg_type != "group") or not payload_gid or payload_gid != clean_gid:
            return TargetGroupCheckResult(False, None, "目标消息不属于当前群聊，已拒绝贴 ㊗")

        sender_id, sender_name, summary = summarize_onebot_payload(payload)
        item = CachedMessageSummary(
            message_id=clean_id,
            sender_id=sender_id,
            sender_name=sender_name,
            summary=summary,
            is_self=bool(sender_id and bot_id and sender_id == bot_id),
            group_id=payload_gid,
            cached_at=time.time(),
        )
        if item.summary:
            self._put(item)
        return TargetGroupCheckResult(True, item, "")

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

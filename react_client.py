"""NapCat 贴表情 RPC 封装、限频冷却与 Maisaka 上下文回写。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time
from typing import Any, Mapping

from .emoji_codec import ZHU_EMOJI_ID, decode_emoji_id


@dataclass(frozen=True)
class RecentZhuTarget:
    """群内最近刚被别人贴过 ㊗ 的目标消息。"""

    message_id: str
    owner_name: str
    snippet: str
    expires_at: float


class ReactCooldownGuard:
    """群冷却、跟祝独立冷却、单用户冷却及消息级别去重防重。"""

    def __init__(self) -> None:
        self._group_last_at: dict[str, float] = {}
        self._follow_group_last_at: dict[str, float] = {}
        self._user_last_at: dict[tuple[str, str], float] = {}
        self._seen_messages: dict[str, float] = {}
        self._stream_cache: dict[str, tuple[str, float]] = {}
        self._recent_zhu_targets: dict[str, RecentZhuTarget] = {}

    def is_group_or_user_cooled_down(
        self,
        *,
        group_id: str,
        user_id: str,
        group_cooldown: int,
        user_cooldown: int,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """仅检查群级与用户级冷却，供异步任务加锁二次校验复用。"""
        ts = time.time() if now is None else now
        self._prune(ts)
        if group_cooldown > 0:
            last_g = self._group_last_at.get(group_id, 0.0)
            if ts - last_g < group_cooldown:
                return False, f"group_cooldown({ts - last_g:.1f}s/{group_cooldown}s)"
        if user_cooldown > 0 and user_id:
            last_u = self._user_last_at.get((group_id, user_id), 0.0)
            if ts - last_u < user_cooldown:
                return False, f"user_cooldown({ts - last_u:.1f}s/{user_cooldown}s)"
        return True, ""

    def can_auto_react(
        self,
        *,
        group_id: str,
        user_id: str,
        message_id: str,
        group_cooldown: int,
        user_cooldown: int,
        now: float | None = None,
    ) -> tuple[bool, str]:
        ts = time.time() if now is None else now
        self._prune(ts)
        if message_id in self._seen_messages:
            return False, "already_reacted_message"
        return self.is_group_or_user_cooled_down(
            group_id=group_id,
            user_id=user_id,
            group_cooldown=group_cooldown,
            user_cooldown=user_cooldown,
            now=ts,
        )

    def can_follow_zhu(
        self,
        *,
        group_id: str,
        message_id: str,
        follow_cooldown: int,
        now: float | None = None,
    ) -> tuple[bool, str]:
        ts = time.time() if now is None else now
        self._prune(ts)
        if not message_id or message_id in self._seen_messages:
            return False, "already_reacted_message"
        return self.is_follow_group_cooled_down(
            group_id=group_id,
            follow_cooldown=follow_cooldown,
            now=ts,
        )

    def is_follow_group_cooled_down(
        self,
        *,
        group_id: str,
        follow_cooldown: int,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """仅检查跟祝群级冷却，供异步任务加锁二次校验复用。"""
        ts = time.time() if now is None else now
        self._prune(ts)
        if follow_cooldown > 0 and group_id:
            last_f = self._follow_group_last_at.get(group_id, 0.0)
            if ts - last_f < follow_cooldown:
                return False, f"follow_cooldown({ts - last_f:.1f}s/{follow_cooldown}s)"
        return True, ""

    def mark_follow_reacted(self, *, group_id: str, message_id: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        if message_id:
            self._seen_messages[message_id] = ts + 1800.0
        if group_id:
            self._follow_group_last_at[group_id] = ts

    def record_recent_zhu_target(
        self,
        *,
        group_id: str,
        message_id: str,
        owner_name: str,
        snippet: str,
        ttl_seconds: int,
        now: float | None = None,
    ) -> None:
        if not group_id or not message_id or ttl_seconds <= 0:
            return
        ts = time.time() if now is None else now
        self._recent_zhu_targets[group_id] = RecentZhuTarget(
            message_id=message_id,
            owner_name=owner_name,
            snippet=snippet,
            expires_at=ts + ttl_seconds,
        )

    def get_recent_zhu_target(self, group_id: str, now: float | None = None) -> RecentZhuTarget | None:
        item = self._recent_zhu_targets.get(group_id)
        if item is None:
            return None
        ts = time.time() if now is None else now
        if item.expires_at <= ts:
            self._recent_zhu_targets.pop(group_id, None)
            return None
        return item

    def has_seen_message(self, message_id: str) -> bool:
        return bool(message_id and message_id in self._seen_messages)

    def mark_message_attempted(self, message_id: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        self._seen_messages[message_id] = ts + 1800.0

    def mark_reacted(self, *, group_id: str, user_id: str, message_id: str, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        self._seen_messages[message_id] = ts + 1800.0
        if group_id:
            self._group_last_at[group_id] = ts
        if group_id and user_id:
            self._user_last_at[(group_id, user_id)] = ts

    def cache_stream_id(self, group_id: str, stream_id: str, *, ttl: float = 300.0) -> None:
        if group_id and stream_id:
            self._stream_cache[group_id] = (stream_id, time.time() + ttl)

    def get_cached_stream_id(self, group_id: str) -> str:
        entry = self._stream_cache.get(group_id)
        if entry is None:
            return ""
        stream_id, exp = entry
        if exp <= time.time():
            self._stream_cache.pop(group_id, None)
            return ""
        return stream_id

    def clear(self) -> None:
        self._group_last_at.clear()
        self._follow_group_last_at.clear()
        self._user_last_at.clear()
        self._seen_messages.clear()
        self._stream_cache.clear()
        self._recent_zhu_targets.clear()

    def _prune(self, now: float) -> None:
        if len(self._seen_messages) > 500:
            expired_msgs = [k for k, exp in self._seen_messages.items() if exp <= now]
            for k in expired_msgs:
                self._seen_messages.pop(k, None)
        if len(self._user_last_at) > 500:
            stale_users = [k for k, ts in self._user_last_at.items() if now - ts > 3600.0]
            for k in stale_users:
                self._user_last_at.pop(k, None)


def resolve_adapter_api_name(adapter_plugin_id: str, short_name: str) -> str:
    """解析跨插件 API 调用名；留空使用短名自动匹配，有冲突时拼全名。"""
    provider = str(adapter_plugin_id or "").strip()
    return f"{provider}.{short_name}" if provider else short_name


def normalize_message_id_param(message_id: Any) -> int | str:
    """将消息 ID 规范化为适配器接受的整型或非空字符串。"""
    raw = str(message_id or "").strip()
    if not raw:
        raise ValueError("message_id 不能为空")
    if raw.lstrip("-").isdigit() and raw != "-":
        return int(raw)
    return raw


def normalize_emoji_id_param(emoji_id: Any) -> int:
    """将 emoji_id 规范化为正整数（适配 snowluma-adapter _normalize_positive_int）。"""
    raw = str(emoji_id or "").strip() or ZHU_EMOJI_ID
    if not raw.isdigit():
        raise ValueError(f"emoji_id 必须是正整数: {emoji_id!r}")
    val = int(raw)
    if val <= 0:
        raise ValueError(f"emoji_id 必须大于 0: {emoji_id!r}")
    return val


def is_already_reacted_error(detail: str) -> bool:
    """识别对端返回“已设置过该表情”(OIDB 65002)，按幂等重复处理。"""
    clean = str(detail or "")
    return "65002" in clean or "已经设置过该表情" in clean


def is_api_call_success(resp: Any) -> tuple[bool, str]:
    """统一判断 Host/Adapter 包装后的贴表情响应是否成功。"""
    if resp is None:
        return False, "适配器无响应 (resp=None)"
    if isinstance(resp, Mapping):
        if resp.get("success") is False:
            return False, str(resp.get("error") or "宿主 API 调用失败")
        status = str(resp.get("status") or "").strip().lower()
        if status and status != "ok":
            return False, f"适配器返回状态 status={status}"
        retcode = resp.get("retcode")
        if isinstance(retcode, int) and retcode not in (0, 1):
            return False, f"适配器返回错误码 retcode={retcode}"
    return True, "ok"


async def call_set_emoji_like(
    *,
    ctx: Any,
    adapter_plugin_id: str,
    message_id: Any,
    emoji_id: Any = ZHU_EMOJI_ID,
    set_like: bool = True,
) -> tuple[bool, str]:
    """通过 SDK 公开适配器 API 给指定消息贴表情。"""
    try:
        msg_id_param = normalize_message_id_param(message_id)
        emoji_id_param = normalize_emoji_id_param(emoji_id)
    except ValueError as exc:
        return False, str(exc)

    api_name = resolve_adapter_api_name(adapter_plugin_id, "adapter.napcat.message.set_msg_emoji_like")
    try:
        resp = await asyncio.wait_for(
            ctx.api.call(
                api_name,
                message_id=msg_id_param,
                emoji_id=emoji_id_param,
                set=bool(set_like),
            ),
            timeout=8.0,
        )
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

    ok, detail = is_api_call_success(resp)
    if ok:
        return True, "ok"
    return False, detail


async def resolve_group_stream_id(
    *,
    ctx: Any,
    cooldown_guard: ReactCooldownGuard,
    group_id: str,
    inbound_stream_id: str = "",
) -> str:
    """获取群聊对应的真实 stream_id（优先入站值与缓存，其次查询 Host）。"""
    clean_in = str(inbound_stream_id or "").strip()
    if clean_in:
        cooldown_guard.cache_stream_id(group_id, clean_in)
        return clean_in
    if not group_id:
        return ""
    cached = cooldown_guard.get_cached_stream_id(group_id)
    if cached:
        return cached
    try:
        resp = await asyncio.wait_for(
            ctx.chat.get_stream_by_group_id(group_id=group_id, platform="qq"),
            timeout=3.0,
        )
        if isinstance(resp, Mapping) and resp.get("success") is True:
            stream = resp.get("stream")
            if isinstance(stream, Mapping):
                sid = str(stream.get("stream_id") or stream.get("session_id") or "").strip()
                if sid:
                    cooldown_guard.cache_stream_id(group_id, sid)
                    return sid
    except Exception:
        ctx.logger.debug("chat.get_stream_by_group_id 查询异常 group=%s", group_id, exc_info=True)
    return ""


async def append_react_context(
    *,
    ctx: Any,
    stream_id: str,
    actor_name: str,
    target_snippet: str,
    emoji_id: str,
    reason: str,
    custom_text: str = "",
) -> None:
    """把小岳主动贴或跟祝 ㊗ 的动作写入 Maisaka 上下文，保持自身记忆连贯。"""
    if not stream_id:
        return
    decoded = decode_emoji_id(emoji_id)
    snippet = target_snippet.strip() or "那条消息"
    owner = actor_name.strip() or "群友"
    reason_suffix = f"（{reason}）" if reason else ""
    text = custom_text.strip() or f"我给 {owner} 的消息「{snippet}」贴了 {decoded.display} 表情{reason_suffix}"
    try:
        resp = await asyncio.wait_for(
            ctx.maisaka.context.append(
                stream_id=stream_id,
                segments=[{"type": "text", "content": text}],
                visible_text=text,
                source_kind="plugin:hongyue.zhu-react:self_react",
            ),
            timeout=3.0,
        )
        if isinstance(resp, Mapping) and resp.get("success") is False:
            ctx.logger.debug("写入 Maisaka 上下文失败 stream=%s err=%s", stream_id, resp.get("error"))
    except Exception:
        ctx.logger.debug("写入 Maisaka 上下文异常 stream=%s", stream_id, exc_info=True)

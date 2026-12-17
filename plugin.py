"""㊗（12951）恶搞贴表情插件 — MaiBot SDK v2。

功能职责：
1. 在 chat.receive.before_process 解码 group_msg_emoji_like 中的未知表情码点（如 12951 -> ㊗）
   并反查被贴表情的原消息内容与发送者，附上群聊恶搞语义提示后写回消息。
2. 当别人对群消息贴了 ㊗ 时，无需指令，直接按概率判断自动凑热闹“跟祝”（+1 同款 ㊗）。
3. 在 chat.receive.after_process 旁路识别群聊恶搞、整活、立 flag、口语跟祝正则（非指令）、
   搞笑斗图及被贴 ㊗ 回敬信号，高概率贴上 ㊗ 并同步记录到 Maisaka 上下文。
4. 暴露 @Tool("zhu_react") 给 Maisaka，在聊天决策想皮一下时主动贴 ㊗。
"""

from __future__ import annotations

import asyncio
import copy
import random
from typing import Any, ClassVar, Mapping, cast

from maibot_sdk import HookHandler, HookResult, MaiBotPlugin, Tool
from maibot_sdk.types import ErrorPolicy, HookMode, HookOrder, ToolParamType, ToolParameterInfo

from .config_schema import ZhuReactConfig
from .emoji_codec import (
    ZHU_EMOJI_ID,
    decode_emoji_id,
    extract_zhu_count,
    format_emoji_like_notice,
)
from .message_lookup import (
    CachedMessageSummary,
    MessageLookupService,
    extract_bot_id,
    extract_group_id,
    summarize_session_message,
    truncate_summary,
)
from .prank_detector import (
    RetaliationTracker,
    analyze_local_signals,
    evaluate_prank_candidate,
    has_media_content,
    is_serious_or_negative,
)
from .react_client import (
    ReactCooldownGuard,
    append_react_context,
    call_set_emoji_like,
    is_already_reacted_error,
    resolve_adapter_api_name,
    resolve_group_stream_id,
)

PLUGIN_VERSION = "1.0.2"
_MAX_PENDING_TASKS = 16


class ZhuReactPlugin(MaiBotPlugin):
    """贴祝插件主类。"""

    config_model: ClassVar[type[ZhuReactConfig] | None] = ZhuReactConfig

    def __init__(self) -> None:
        super().__init__()
        self._lookup = MessageLookupService(max_entries=1200)
        self._retaliation = RetaliationTracker(max_entries=512)
        self._cooldown = ReactCooldownGuard()
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._group_locks: dict[str, asyncio.Lock] = {}
        self._whitelist_groups: set[str] = set()
        self._blacklist_groups: set[str] = set()
        self._cached_bot_id: str = ""
        self._bot_name: str = "麦麦"
        self._shutting_down: bool = False
        self._rng: random.Random = random.Random()

    # ===== 生命周期 =====

    async def on_load(self) -> None:
        self._shutting_down = False
        self._refresh_group_sets()
        await self._refresh_bot_identity()
        self.ctx.logger.info(
            "贴祝插件(v%s)初始化完成 (emoji_id=%s, bot_id=%s, bot_name=%s)",
            PLUGIN_VERSION,
            self.config.plugin.target_emoji_id or ZHU_EMOJI_ID,
            self._cached_bot_id or "-",
            self._bot_name,
        )

    async def on_unload(self) -> None:
        self._shutting_down = True
        tasks = [t for t in self._pending_tasks if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._pending_tasks.clear()
        self._group_locks.clear()
        self._lookup.clear()
        self._retaliation.clear()
        self._cooldown.clear()

    async def on_config_update(
        self, scope: str, config_data: dict[str, Any], version: str
    ) -> None:
        del config_data, version
        if scope == "self":
            self._refresh_group_sets()
            self.ctx.logger.info("ZhuReactPlugin 配置已热更新。")

    # ===== 基础辅助 =====

    def _refresh_group_sets(self) -> None:
        cfg = cast(ZhuReactConfig, self.config)
        self._whitelist_groups = set(cfg.plugin.group_whitelist)
        self._blacklist_groups = set(cfg.plugin.group_blacklist)

    async def _refresh_bot_identity(self) -> None:
        try:
            qq = await asyncio.wait_for(self.ctx.config.get("bot.qq_account", ""), timeout=2.0)
            if qq is not None and str(qq).strip():
                self._cached_bot_id = str(qq).strip()
        except Exception:
            self.ctx.logger.debug("读取 bot.qq_account 失败，将使用入站 account_id 兜底", exc_info=True)
        try:
            nick = await asyncio.wait_for(self.ctx.config.get("bot.nickname", ""), timeout=2.0)
            if nick is not None and str(nick).strip():
                self._bot_name = str(nick).strip()
        except Exception:
            self.ctx.logger.debug("读取 bot.nickname 失败，将使用默认称呼", exc_info=True)

    def _is_group_allowed(self, group_id: str) -> bool:
        if not group_id:
            return False
        if group_id in self._blacklist_groups:
            return False
        if self._whitelist_groups and group_id not in self._whitelist_groups:
            return False
        return True

    def _resolve_bot_id(self, message: Mapping[str, Any]) -> str:
        bot_id = extract_bot_id(message, self._cached_bot_id)
        if bot_id and not self._cached_bot_id:
            self._cached_bot_id = bot_id
        return bot_id

    def _adapter_api_name(self, short_name: str) -> str:
        cfg = cast(ZhuReactConfig, self.config)
        return resolve_adapter_api_name(cfg.plugin.adapter_plugin_id, short_name)

    def _get_group_lock(self, scope_key: str) -> asyncio.Lock:
        lock = self._group_locks.get(scope_key)
        if lock is None:
            lock = asyncio.Lock()
            self._group_locks[scope_key] = lock
        return lock

    def _spawn_task(self, coro: Any) -> None:
        if self._shutting_down or len(self._pending_tasks) >= _MAX_PENDING_TASKS:
            try:
                coro.close()
            except Exception:
                pass
            return
        task = asyncio.create_task(coro)
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    @staticmethod
    def _extract_actor_info(message: Mapping[str, Any]) -> tuple[str, str]:
        info = message.get("message_info")
        user_info = info.get("user_info") if isinstance(info, Mapping) else {}
        if not isinstance(user_info, Mapping):
            user_info = {}
        user_id = str(user_info.get("user_id") or message.get("user_id") or "").strip()
        user_name = str(
            user_info.get("user_cardname") or user_info.get("user_nickname") or "群友"
        ).strip()
        return user_id, user_name

    def _is_self_message(self, message: Mapping[str, Any], user_id: str) -> bool:
        if message.get("is_self") or message.get("from_self"):
            return True
        bot_id = self._resolve_bot_id(message)
        return bool(user_id and bot_id and user_id == bot_id)

    # ===== 链路 A：入站贴表情事件识别、改写与自动跟祝 =====

    @HookHandler(
        "chat.receive.before_process",
        name="zhu_react_emoji_like_decoder",
        description="缓存普通消息摘要，解码群消息贴表情通知并触发概率自动跟祝",
        mode=HookMode.BLOCKING,
        order=HookOrder.NORMAL,
        timeout_ms=8000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_before_process(
        self,
        message: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> HookResult:
        cfg = cast(ZhuReactConfig, self.config)
        if not cfg.plugin.enabled or not isinstance(message, dict):
            return HookResult(action="continue")

        bot_id = self._resolve_bot_id(message)
        group_id = extract_group_id(message)
        if not message.get("is_notify"):
            if group_id and self._is_group_allowed(group_id):
                self._lookup.record_session_message(message, bot_id=bot_id)
            return HookResult(action="continue")

        if not group_id:
            return HookResult(action="continue")

        info = message.get("message_info")
        add_cfg = info.get("additional_config") if isinstance(info, Mapping) else None
        if not isinstance(add_cfg, Mapping):
            return HookResult(action="continue")
        if str(add_cfg.get("napcat_notice_type") or "").strip() != "group_msg_emoji_like":
            return HookResult(action="continue")

        payload = add_cfg.get("napcat_notice_payload")
        if not isinstance(payload, Mapping):
            return HookResult(action="continue")

        likes = payload.get("likes")
        target_msg_id = str(payload.get("message_id") or "").strip()
        actor_id, actor_name = self._extract_actor_info(message)
        if not actor_id:
            actor_id = str(payload.get("user_id") or "").strip()
        stream_id = str(message.get("session_id") or "").strip()

        target_summary = await self._lookup.resolve_target_summary(
            ctx=self.ctx,
            adapter_api_resolver=self._adapter_api_name,
            message_id=target_msg_id,
            stream_id=stream_id,
            group_id=group_id,
            bot_id=bot_id,
            timeout_seconds=cfg.notice_rewrite.lookup_timeout_seconds,
        )
        target_desc = self._lookup.format_target_description(target_summary, bot_name=self._bot_name)
        zhu_count = extract_zhu_count(likes)

        if self._is_group_allowed(group_id) and actor_id and actor_id != bot_id and zhu_count > 0:
            self._handle_inbound_zhu_reaction(
                cfg=cfg,
                group_id=group_id,
                stream_id=stream_id,
                actor_id=actor_id,
                actor_name=actor_name,
                target_msg_id=target_msg_id,
                target_summary=target_summary,
                zhu_count=zhu_count,
            )

        if not cfg.notice_rewrite.enabled:
            return HookResult(action="continue")

        rewritten = format_emoji_like_notice(
            actor_name=actor_name,
            target_desc=target_desc,
            message_id=target_msg_id,
            likes=likes,
            include_meaning_hint=cfg.notice_rewrite.include_meaning_hint,
        )

        mutated = copy.deepcopy(message)
        mutated["raw_message"] = [{"type": "text", "data": rewritten}]
        mutated["processed_plain_text"] = rewritten
        if "display_message" in mutated:
            mutated["display_message"] = rewritten

        self.ctx.logger.info("已解码群贴表情事件: group=%s text=%s", group_id, rewritten)
        return HookResult(
            action="continue",
            modified_kwargs={**kwargs, "message": mutated},
        )

    def _handle_inbound_zhu_reaction(
        self,
        *,
        cfg: ZhuReactConfig,
        group_id: str,
        stream_id: str,
        actor_id: str,
        actor_name: str,
        target_msg_id: str,
        target_summary: CachedMessageSummary | None,
        zhu_count: int,
    ) -> None:
        """处理别人贴 ㊗ 的信号：记录回敬窗口、近期跟祝目标，并按概率直接跟祝。"""
        if target_summary is None or target_summary.is_self:
            self._retaliation.record(
                group_id=group_id,
                user_id=actor_id,
                window_seconds=cfg.notice_rewrite.retaliation_window_seconds,
            )

        target_owner = (
            self._bot_name
            if (target_summary and target_summary.is_self)
            else (target_summary.sender_name if target_summary else "群友")
        )
        target_snippet = target_summary.summary if target_summary else ""

        if target_msg_id:
            self._cooldown.record_recent_zhu_target(
                group_id=group_id,
                message_id=target_msg_id,
                owner_name=target_owner,
                snippet=target_snippet,
                ttl_seconds=cfg.follow_zhu.recent_target_ttl_seconds,
            )

        if not cfg.follow_zhu.enabled or not target_msg_id:
            return
        if target_summary is not None and target_summary.is_self and not cfg.follow_zhu.follow_own_message:
            return
        if target_snippet and is_serious_or_negative(target_snippet):
            return

        can_follow, reason = self._cooldown.can_follow_zhu(
            group_id=group_id,
            message_id=target_msg_id,
            follow_cooldown=cfg.follow_zhu.follow_cooldown_seconds,
        )
        if not can_follow:
            self.ctx.logger.debug("自动跟祝跳过: group=%s msg=%s reason=%s", group_id, target_msg_id, reason)
            return

        chance = cfg.follow_zhu.auto_follow_chance
        if zhu_count >= 2:
            chance = min(0.95, chance + cfg.follow_zhu.crowd_bonus_chance)
        if chance <= 0.0 or self._rng.random() > chance:
            self.ctx.logger.debug(
                "自动跟祝本轮概率未抽中: group=%s msg=%s p=%.2f count=%d",
                group_id, target_msg_id, chance, zhu_count,
            )
            return

        self._cooldown.mark_message_attempted(target_msg_id)
        self._spawn_task(
            self._run_auto_follow_zhu(
                group_id=group_id,
                inbound_stream_id=stream_id,
                actor_name=actor_name,
                target_msg_id=target_msg_id,
                target_owner=target_owner,
                target_snippet=target_snippet,
                chance=chance,
                zhu_count=zhu_count,
            )
        )

    async def _run_auto_follow_zhu(
        self,
        *,
        group_id: str,
        inbound_stream_id: str,
        actor_name: str,
        target_msg_id: str,
        target_owner: str,
        target_snippet: str,
        chance: float,
        zhu_count: int,
    ) -> None:
        cfg = cast(ZhuReactConfig, self.config)
        emoji_id = cfg.plugin.target_emoji_id or ZHU_EMOJI_ID
        async with self._get_group_lock(f"follow:{group_id}"):
            can_follow, cd_reason = self._cooldown.is_follow_group_cooled_down(
                group_id=group_id,
                follow_cooldown=cfg.follow_zhu.follow_cooldown_seconds,
            )
            if not can_follow:
                self.ctx.logger.debug("并发二次校验跳过跟祝: group=%s msg=%s reason=%s", group_id, target_msg_id, cd_reason)
                return

            ok, detail = await call_set_emoji_like(
                ctx=self.ctx,
                adapter_plugin_id=cfg.plugin.adapter_plugin_id,
                message_id=target_msg_id,
                emoji_id=emoji_id,
                set_like=True,
            )
            if not ok:
                if is_already_reacted_error(detail):
                    self._cooldown.mark_message_attempted(target_msg_id)
                    self.ctx.logger.info(
                        "自动跟祝目标此前已贴过表情，跳过重复动作: group=%s msg=%s",
                        group_id, target_msg_id,
                    )
                    return
                self.ctx.logger.warning(
                    "自动跟祝失败: group=%s msg=%s detail=%s",
                    group_id, target_msg_id, detail,
                )
                return

            self._cooldown.mark_follow_reacted(group_id=group_id, message_id=target_msg_id)
        decoded = decode_emoji_id(emoji_id)
        self.ctx.logger.info(
            "自动跟祝 %s 成功: group=%s actor=%s target_msg=%s count=%d p=%.2f",
            decoded.display, group_id, actor_name, target_msg_id, zhu_count, chance,
        )
        if cfg.follow_zhu.record_to_context:
            stream_id = await resolve_group_stream_id(
                ctx=self.ctx,
                cooldown_guard=self._cooldown,
                group_id=group_id,
                inbound_stream_id=inbound_stream_id,
            )
            if stream_id:
                snippet_part = f"「{target_snippet}」" if target_snippet else f"(ID:{target_msg_id})"
                custom = f"看到 {actor_name} 给 {target_owner} 的消息{snippet_part}贴了 {decoded.display}，我也顺手跟了一个 {decoded.display} 凑热闹"
                await append_react_context(
                    ctx=self.ctx,
                    stream_id=stream_id,
                    actor_name=target_owner,
                    target_snippet=target_snippet,
                    emoji_id=emoji_id,
                    reason="自动跟祝",
                    custom_text=custom,
                )

    # ===== 链路 B：旁路恶搞与自然口语跟祝高概率自动贴 ㊗ =====

    @HookHandler(
        "chat.receive.after_process",
        name="zhu_react_prank_observer",
        description="观察群聊消息、口语跟祝正则与表情包，恶搞/整活/回敬场景下高概率贴 ㊗",
        mode=HookMode.OBSERVE,
        order=HookOrder.LATE,
        timeout_ms=10000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def handle_after_process(
        self,
        message: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        cfg = cast(ZhuReactConfig, self.config)
        if not cfg.plugin.enabled or not isinstance(message, dict):
            return

        if message.get("is_notify") or message.get("is_command"):
            return

        group_id = extract_group_id(message)
        if not self._is_group_allowed(group_id):
            return

        bot_id = self._resolve_bot_id(message)
        self._lookup.record_session_message(message, bot_id=bot_id)

        if not cfg.auto_zhu.enabled:
            return

        msg_id = str(message.get("message_id") or "").strip()
        if not msg_id or msg_id.startswith("qq-notice-"):
            return

        user_id, user_name = self._extract_actor_info(message)
        if self._is_self_message(message, user_id):
            return

        can_try, _reason = self._cooldown.can_auto_react(
            group_id=group_id,
            user_id=user_id,
            message_id=msg_id,
            group_cooldown=cfg.auto_zhu.group_cooldown_seconds,
            user_cooldown=cfg.auto_zhu.user_cooldown_seconds,
        )
        if not can_try:
            return

        text = str(message.get("processed_plain_text") or "").strip()
        is_media = has_media_content(message, text)
        is_retaliation = self._retaliation.has_pending(group_id, user_id)
        eligible, _, category, _ = analyze_local_signals(
            text=text,
            is_media=is_media,
            is_retaliation=is_retaliation,
            is_mentioned_bot=bool(message.get("is_mentioned") or message.get("is_at")),
        )
        if not eligible:
            return
        if category == "follow_phrase" and not cfg.follow_zhu.enabled:
            return

        if is_media and not cfg.auto_zhu.react_to_media and not text.replace("[表情包]", "").replace("[图片]", "").strip():
            return

        self._cooldown.mark_message_attempted(msg_id)
        self._spawn_task(
            self._run_auto_zhu_react(
                message=copy.deepcopy(message),
                group_id=group_id,
                user_id=user_id,
                user_name=user_name,
                message_id=msg_id,
                is_retaliation=is_retaliation,
            )
        )

    async def _run_auto_zhu_react(
        self,
        *,
        message: dict[str, Any],
        group_id: str,
        user_id: str,
        user_name: str,
        message_id: str,
        is_retaliation: bool,
    ) -> None:
        cfg = cast(ZhuReactConfig, self.config)
        async with self._get_group_lock(f"auto:{group_id}"):
            can_cd, cd_reason = self._cooldown.is_group_or_user_cooled_down(
                group_id=group_id,
                user_id=user_id,
                group_cooldown=cfg.auto_zhu.group_cooldown_seconds,
                user_cooldown=cfg.auto_zhu.user_cooldown_seconds,
            )
            if not can_cd:
                self.ctx.logger.debug(
                    "并发二次校验跳过旁路贴 ㊗: group=%s msg=%s reason=%s",
                    group_id, message_id, cd_reason,
                )
                return

            stream_id = await resolve_group_stream_id(
                ctx=self.ctx,
                cooldown_guard=self._cooldown,
                group_id=group_id,
                inbound_stream_id=str(message.get("session_id") or "").strip(),
            )
            decision = await evaluate_prank_candidate(
                ctx=self.ctx,
                cfg=cfg,
                message=message,
                stream_id=stream_id,
                group_id=group_id,
                sender_name=user_name,
                is_retaliation=is_retaliation,
                bot_name=self._bot_name,
                rng=self._rng,
            )
            if not decision.should_react:
                self.ctx.logger.debug(
                    "旁路贴 ㊗ 跳过: group=%s msg=%s category=%s reason=%s",
                    group_id, message_id, decision.category, decision.reason,
                )
                return

            # 口语正则命中“跟祝/祝了”时，优先去跟群里最近被贴 ㊗ 且我还没跟过的原消息
            target_msg_id = message_id
            target_owner = user_name
            _, _, target_snippet = summarize_session_message(message)
            if decision.category == "follow_phrase":
                recent_zhu = self._cooldown.get_recent_zhu_target(group_id)
                if (
                    recent_zhu is not None
                    and not self._cooldown.has_seen_message(recent_zhu.message_id)
                    and not (recent_zhu.snippet and is_serious_or_negative(recent_zhu.snippet))
                ):
                    target_msg_id = recent_zhu.message_id
                    target_owner = recent_zhu.owner_name
                    target_snippet = recent_zhu.snippet

            emoji_id = cfg.plugin.target_emoji_id or ZHU_EMOJI_ID
            ok, detail = await call_set_emoji_like(
                ctx=self.ctx,
                adapter_plugin_id=cfg.plugin.adapter_plugin_id,
                message_id=target_msg_id,
                emoji_id=emoji_id,
                set_like=True,
            )
            if not ok:
                if is_already_reacted_error(detail):
                    self._cooldown.mark_message_attempted(target_msg_id)
                    self.ctx.logger.info(
                        "旁路目标此前已贴过表情，跳过重复动作: group=%s msg=%s",
                        group_id, target_msg_id,
                    )
                    return
                self.ctx.logger.warning(
                    "旁路贴 ㊗ 失败: group=%s msg=%s detail=%s",
                    group_id, target_msg_id, detail,
                )
                return

            self._cooldown.mark_reacted(group_id=group_id, user_id=user_id, message_id=target_msg_id)
        if is_retaliation:
            self._retaliation.consume(group_id, user_id)

        decoded = decode_emoji_id(emoji_id)
        self.ctx.logger.info(
            "旁路贴 %s 成功: group=%s target=%s msg=%s category=%s p=%.2f reason=%s",
            decoded.display, group_id, target_owner, target_msg_id,
            decision.category, decision.probability, decision.reason,
        )
        if cfg.auto_zhu.record_to_context and stream_id:
            await append_react_context(
                ctx=self.ctx,
                stream_id=stream_id,
                actor_name=target_owner,
                target_snippet=target_snippet,
                emoji_id=emoji_id,
                reason=decision.reason,
            )

    # ===== 链路 C：Maisaka 主动贴 ㊗ 工具 =====

    async def _resolve_tool_group_context(
        self,
        *,
        stream_id: str,
        group_id: str,
    ) -> tuple[str, str, list[Mapping[str, Any]], str | None]:
        """解析并交叉核验工具调用所属的群与会话，防止上下文参数错配。"""
        effective_sid = stream_id
        effective_gid = group_id
        if not effective_sid and effective_gid:
            effective_sid = await resolve_group_stream_id(
                ctx=self.ctx,
                cooldown_guard=self._cooldown,
                group_id=effective_gid,
                inbound_stream_id="",
            )

        recent_messages: list[Mapping[str, Any]] = []
        if effective_sid:
            try:
                recent_resp = await asyncio.wait_for(
                    self.ctx.message.get_recent(chat_id=effective_sid, limit=15),
                    timeout=3.0,
                )
                if isinstance(recent_resp, Mapping) and isinstance(recent_resp.get("messages"), list):
                    recent_messages = [
                        item for item in recent_resp["messages"] if isinstance(item, Mapping)
                    ]
            except Exception:
                self.ctx.logger.debug("zhu_react 获取近期消息失败 stream=%s", effective_sid, exc_info=True)

        recent_gids = {
            gid for gid in (extract_group_id(item) for item in recent_messages) if gid
        }
        if effective_gid:
            if any(gid != effective_gid for gid in recent_gids):
                return "", "", [], "当前会话与群聊归属不一致，已拒绝贴 ㊗"
            if stream_id:
                canonical_sid = await resolve_group_stream_id(
                    ctx=self.ctx,
                    cooldown_guard=self._cooldown,
                    group_id=effective_gid,
                    inbound_stream_id="",
                )
                if canonical_sid and canonical_sid != stream_id:
                    return "", "", [], "当前会话与群聊归属不一致，已拒绝贴 ㊗"
        elif len(recent_gids) == 1:
            effective_gid = next(iter(recent_gids))
        elif len(recent_gids) > 1:
            return "", "", [], "当前会话群归属不明确，已拒绝贴 ㊗"

        if not effective_gid:
            return "", "", [], "未识别到群聊信息，无法贴 ㊗"
        if not self._is_group_allowed(effective_gid):
            return "", "", [], "当前群未启用 ㊗ 贴表情"
        return effective_gid, effective_sid, recent_messages, None

    def _pick_latest_react_target(
        self,
        recent_messages: list[Mapping[str, Any]],
        *,
        group_id: str,
        stream_id: str,
    ) -> tuple[str, str, str, str]:
        """当工具未指定 target_message_id 时，从当前群近期消息挑一条非本人普通消息。"""
        for item in reversed(recent_messages):
            mid = str(item.get("message_id") or "").strip()
            if not mid or mid.startswith("qq-notice-") or item.get("is_notify"):
                continue
            item_gid = extract_group_id(item)
            item_sid = str(item.get("session_id") or "").strip()
            if (item_gid and item_gid != group_id) or (stream_id and item_sid and item_sid != stream_id):
                continue
            if not item_gid and not stream_id:
                continue
            uid, uname, txt = summarize_session_message(item)
            if self._is_self_message(item, uid):
                continue
            return mid, uid, uname, txt
        return "", "", "群友", ""

    @Tool(
        "zhu_react",
        brief_description="给群聊消息贴一个 ㊗ 表情，表达恶搞、起哄、跟祝或给抽象整活盖章",
        detailed_description=(
            "给 QQ 群聊里的指定消息贴上『㊗（emoji_id=12951）』表情。\n\n"
            "『㊗』在群聊里的真实含义：\n"
            "- 不是正经拜年祝福，而是群友间常用的『恶搞、起哄、跟祝凑热闹、阴阳祝贺、给抽象发言或沙雕表情包盖章』。\n"
            "- 适用于：群友立 flag、晒卡炫耀、发搞笑/抽象表情包、说出逆天话、看到别人贴了 ㊗ 想跟风一起祝、或刚有人给你贴了 ㊗ 想反手回敬。\n"
            "- 禁止用于：群友真正在难过、生病、吵架、求助急事等严肃负面语境。\n\n"
            "提示：不想专门发一条消息打断群聊、但又想皮一下或跟着大家『㊗了』时，优先用这个工具。"
        ),
        parameters=[
            ToolParameterInfo(
                name="target_message_id",
                param_type=ToolParamType.STRING,
                description="要贴 ㊗ 的目标消息 ID；留空则自动挑选当前群聊最近一条适合互动的群友消息",
                required=False,
            ),
            ToolParameterInfo(
                name="reason",
                param_type=ToolParamType.STRING,
                description="简短说明为什么要贴 ㊗（如：跟祝起哄、看热闹立flag、回敬恶搞、搞笑表情包）",
                required=False,
            ),
        ],
        chat_scope="group",
        visibility="visible",
    )
    async def handle_zhu_react(
        self,
        target_message_id: str = "",
        reason: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """由 Maisaka 主动决定对群消息贴 ㊗。"""
        cfg = cast(ZhuReactConfig, self.config)
        if not cfg.plugin.enabled:
            return {"success": False, "content": "㊗ 贴表情插件未启用"}

        raw_stream_id = str(kwargs.get("stream_id") or kwargs.get("chat_id") or "").strip()
        raw_group_id = str(kwargs.get("group_id") or "").strip()
        group_id, stream_id, recent_messages, err = await self._resolve_tool_group_context(
            stream_id=raw_stream_id,
            group_id=raw_group_id,
        )
        if err:
            return {"success": False, "content": err}

        clean_target_id = str(target_message_id or "").strip()
        actor_name = "群友"
        actor_id = ""
        snippet = ""

        if clean_target_id:
            verdict = await self._lookup.verify_group_target(
                ctx=self.ctx,
                adapter_api_resolver=self._adapter_api_name,
                message_id=clean_target_id,
                group_id=group_id,
                stream_id=stream_id,
                recent_messages=recent_messages,
                bot_id=self._cached_bot_id,
                timeout_seconds=cfg.notice_rewrite.lookup_timeout_seconds,
            )
            if not verdict.verified:
                self.ctx.logger.warning(
                    "zhu_react 目标消息群归属校验拒绝: group=%s stream=%s target_msg=%s reason=%s",
                    group_id,
                    stream_id,
                    clean_target_id,
                    verdict.reason,
                )
                return {"success": False, "content": verdict.reason}
            if verdict.summary is not None:
                actor_id = verdict.summary.sender_id
                actor_name = verdict.summary.sender_name or actor_name
                snippet = verdict.summary.summary
        else:
            clean_target_id, actor_id, actor_name, snippet = self._pick_latest_react_target(
                recent_messages,
                group_id=group_id,
                stream_id=stream_id,
            )
            if not clean_target_id:
                return {"success": False, "content": "未找到可贴 ㊗ 的目标消息 ID"}

        emoji_id = cfg.plugin.target_emoji_id or ZHU_EMOJI_ID
        ok, detail = await call_set_emoji_like(
            ctx=self.ctx,
            adapter_plugin_id=cfg.plugin.adapter_plugin_id,
            message_id=clean_target_id,
            emoji_id=emoji_id,
            set_like=True,
        )
        if not ok:
            if is_already_reacted_error(detail):
                self._cooldown.mark_message_attempted(clean_target_id)
                return {"success": True, "content": f"{actor_name} 这条消息此前已经贴过 ㊗ 啦"}
            return {"success": False, "content": f"贴 ㊗ 失败：{detail}"}

        self._cooldown.mark_reacted(group_id=group_id, user_id=actor_id, message_id=clean_target_id)
        if actor_id:
            self._retaliation.consume(group_id, actor_id)

        clean_reason = truncate_summary(str(reason or "").strip() or "主动恶搞起哄", limit=30)
        decoded = decode_emoji_id(emoji_id)
        if cfg.auto_zhu.record_to_context and stream_id:
            await append_react_context(
                ctx=self.ctx,
                stream_id=stream_id,
                actor_name=actor_name,
                target_snippet=snippet,
                emoji_id=emoji_id,
                reason=clean_reason,
            )

        summary_part = f"「{snippet}」" if snippet else f"(ID:{clean_target_id})"
        return {
            "success": True,
            "content": f"已给 {actor_name} 的消息{summary_part}贴上 {decoded.display}（{clean_reason}）",
        }


def create_plugin() -> ZhuReactPlugin:
    """Runner 调用的插件工厂入口。"""
    return ZhuReactPlugin()

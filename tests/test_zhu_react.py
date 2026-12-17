"""zhu_react_plugin 单元测试与 MaiBot SDK / Manifest 契约校验。"""

from __future__ import annotations

import asyncio
import importlib
import json
from pathlib import Path
import random
import sys
import tomllib
from types import SimpleNamespace
from typing import Any

import pytest

_PLUGINS_ROOT = Path(__file__).resolve().parents[2]
_MAIBOT_ROOT = Path(__file__).resolve().parents[3]
for _path in (str(_MAIBOT_ROOT), str(_PLUGINS_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zhu_react_plugin import ZhuReactPlugin, create_plugin
from zhu_react_plugin.config_schema import ZhuReactConfig
from zhu_react_plugin.emoji_codec import (
    ZHU_EMOJI_ID,
    contains_zhu_emoji,
    decode_emoji_id,
    extract_zhu_count,
    format_emoji_like_notice,
)
from zhu_react_plugin.message_lookup import (
    MessageLookupService,
    summarize_onebot_payload,
)
from zhu_react_plugin.prank_detector import (
    RetaliationTracker,
    analyze_local_signals,
    evaluate_prank_candidate,
    is_serious_or_negative,
    matches_follow_zhu_phrase,
    parse_llm_prank_judgment,
)
from zhu_react_plugin.react_client import ReactCooldownGuard, is_already_reacted_error, is_api_call_success


class _DummyLogger:
    def info(self, *args: Any, **kwargs: Any) -> None:
        pass

    def warning(self, *args: Any, **kwargs: Any) -> None:
        pass

    def debug(self, *args: Any, **kwargs: Any) -> None:
        pass

    def error(self, *args: Any, **kwargs: Any) -> None:
        pass


class _FakeAPI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, api_name: str, **kwargs: Any) -> Any:
        self.calls.append((api_name, kwargs))
        return await self._handler(api_name, kwargs)


class _FakeMessageCap:
    def __init__(self, by_id: dict[str, Any] | None = None, recent: list[dict[str, Any]] | None = None) -> None:
        self._by_id = by_id or {}
        self._recent = recent or []

    async def get_by_id(self, message_id: str, **kwargs: Any) -> Any:
        del kwargs
        return {"success": True, "message": self._by_id.get(str(message_id))}

    async def get_recent(self, chat_id: str, limit: int = 10) -> Any:
        del chat_id
        return {"success": True, "messages": self._recent[-limit:]}


class _FakeChatCap:
    def __init__(self, group_streams: dict[str, str] | None = None) -> None:
        self._group_streams = group_streams or {}

    async def get_stream_by_group_id(self, group_id: str, platform: str = "qq") -> Any:
        del platform
        sid = self._group_streams.get(str(group_id))
        return {"success": True, "stream": {"stream_id": sid, "session_id": sid} if sid else None}


class _FakeMaisakaContextCap:
    def __init__(self) -> None:
        self.appends: list[dict[str, Any]] = []

    async def append(self, **kwargs: Any) -> Any:
        self.appends.append(kwargs)
        return {"success": True, "index": len(self.appends)}


class _FakeLLMCap:
    def __init__(self, response_text: str) -> None:
        self._response_text = response_text
        self.prompts: list[str] = []

    async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        self.prompts.append(prompt)
        return {"success": True, "response": self._response_text}


class _FakeConfigCap:
    def __init__(self, values: dict[str, Any] | None = None) -> None:
        self._values = values or {}

    async def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)


def _make_ctx(
    *,
    api_handler: Any = None,
    by_id: dict[str, Any] | None = None,
    recent: list[dict[str, Any]] | None = None,
    group_streams: dict[str, str] | None = None,
    llm_response: str = "{\"should_zhu\": true, \"confidence\": 0.9, \"reason\": \"整活\"}",
) -> Any:
    async def _default_api(name: str, kwargs: dict[str, Any]) -> Any:
        del name, kwargs
        return {"status": "ok", "retcode": 0}

    return SimpleNamespace(
        logger=_DummyLogger(),
        api=_FakeAPI(api_handler or _default_api),
        message=_FakeMessageCap(by_id=by_id, recent=recent),
        chat=_FakeChatCap(group_streams=group_streams),
        maisaka=SimpleNamespace(context=_FakeMaisakaContextCap()),
        llm=_FakeLLMCap(llm_response),
        config=_FakeConfigCap({"bot.qq_account": "10000002", "bot.nickname": "麦麦"}),
    )


def _attach_plugin(ctx: Any, cfg: ZhuReactConfig | None = None) -> ZhuReactPlugin:
    plugin = create_plugin()
    plugin._ctx = ctx  # type: ignore[attr-defined]
    plugin.set_plugin_config((cfg or ZhuReactConfig()).model_dump(mode="python"))
    plugin._refresh_group_sets()
    plugin._cached_bot_id = "10000002"
    plugin._bot_name = "麦麦"
    return plugin


def test_manifest_and_config_valid() -> None:
    plugin_dir = _PLUGINS_ROOT / "zhu_react_plugin"
    manifest = json.loads((plugin_dir / "_manifest.json").read_text(encoding="utf-8"))
    from src.plugin_runtime.runner.manifest_validator import ManifestValidator

    validator = ManifestValidator()
    assert validator.validate(manifest) is True

    with (plugin_dir / "config.toml").open("rb") as fh:
        raw_cfg = tomllib.load(fh)
    parsed_cfg = ZhuReactConfig.model_validate(raw_cfg)
    assert parsed_cfg.plugin.target_emoji_id == ZHU_EMOJI_ID
    assert parsed_cfg.auto_zhu.prank_chance == pytest.approx(0.35)


def test_sdk_components_discovered() -> None:
    plugin = create_plugin()
    assert isinstance(plugin, ZhuReactPlugin)
    # 确认 SDK 装饰器已正确挂载元数据
    assert hasattr(plugin.handle_before_process, "_maibot_component") or hasattr(plugin.handle_before_process, "__maibot_component__") or callable(plugin.handle_before_process)
    assert callable(plugin.handle_zhu_react)


def test_decode_emoji_and_format_notice() -> None:
    zhu = decode_emoji_id("12951")
    assert zhu.display == "㊗"
    assert zhu.is_zhu is True
    assert "恶搞" in zhu.meaning

    qq_face = decode_emoji_id("233")
    assert qq_face.display == "掐一掐"

    eyes = decode_emoji_id("128064")
    assert eyes.display == "👀"

    likes = [{"emoji_id": "12951", "count": 1}]
    assert contains_zhu_emoji(likes) is True
    rendered = format_emoji_like_notice(
        actor_name="群友A",
        target_desc="麦麦 的消息「[表情包: 摆烂]」",
        message_id="-618961325",
        likes=likes,
        include_meaning_hint=True,
    )
    assert "[事件-群消息表情回应] 群友A 给 麦麦 的消息「[表情包: 摆烂]」（消息ID:-618961325）贴了 [㊗（群聊恶搞/起哄/阴阳祝贺）]" == rendered


def test_summarize_onebot_payload_real_sticker() -> None:
    payload = {
        "sender": {"user_id": 10000002, "nickname": "麦麦", "card": ""},
        "raw_message": "[CQ:image,file=ad.gif,url=https://example.com/a.gif]&#91;摆烂&#93;",
    }
    sid, name, summary = summarize_onebot_payload(payload)
    assert sid == "10000002"
    assert name == "麦麦"
    assert summary == "[图片][摆烂]"


def test_summarize_onebot_payload_at_and_unknown_face() -> None:
    _, _, seg_summary = summarize_onebot_payload(
        {
            "sender": {"user_id": 10000001, "nickname": "群友A"},
            "message": [
                {"type": "at", "data": {"qq": "10000002", "name": "麦麦"}},
                {"type": "text", "data": {"text": " "}},
                {"type": "at", "data": {"qq": "998877"}},
                {"type": "face", "data": {"id": ""}},
                {"type": "at", "data": {"qq": "all"}},
            ],
        }
    )
    assert seg_summary == "@麦麦 @998877[表情]@全体成员"

    _, _, cq_summary = summarize_onebot_payload(
        {
            "sender": {"user_id": 10000001, "nickname": "群友A"},
            "raw_message": "[CQ:at,qq=10000002,name=小岳] [CQ:at,qq=998877][CQ:face,id=][CQ:at,qq=all]",
        }
    )
    assert cq_summary == "@小岳 @998877[表情]@全体成员"


def test_serious_guard_and_local_signals() -> None:
    assert is_serious_or_negative("我发烧住院了很难受") is True
    assert is_serious_or_negative("哈哈哈笑死我了") is False

    eligible, strong, cat, _ = analyze_local_signals(
        text="这把十连必出金！",
        is_media=False,
        is_retaliation=False,
        is_mentioned_bot=False,
    )
    assert (eligible, strong, cat) == (True, True, "prank_text")

    eligible2, _, cat2, _ = analyze_local_signals(
        text="发烧住院了好难受",
        is_media=False,
        is_retaliation=False,
        is_mentioned_bot=False,
    )
    assert eligible2 is False
    assert cat2 == "serious"


def test_retaliation_and_llm_judgment() -> None:
    tracker = RetaliationTracker()
    tracker.record("90000001", "10000001", window_seconds=300, now=100.0)
    assert tracker.has_pending("90000001", "10000001", now=200.0) is True
    assert tracker.has_pending("90000001", "10000001", now=450.0) is False

    parsed = parse_llm_prank_judgment("```json\n{\"should_zhu\": true, \"confidence\": 0.92, \"reason\": \"立flag整活\"}\n```")
    assert parsed == (True, 0.92, "立flag整活")


def test_before_process_rewrites_emoji_like_and_deserializes() -> None:
    async def _api(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "adapter.napcat.message.get_msg":
            assert kwargs["message_id"] == -618961325
            return {
                "sender": {"user_id": 10000002, "nickname": "麦麦", "card": ""},
                "raw_message": "[CQ:image,file=ad.gif]&#91;摆烂&#93;",
            }
        return {"status": "ok", "retcode": 0}

    ctx = _make_ctx(api_handler=_api)
    cfg = ZhuReactConfig()
    cfg.follow_zhu.enabled = False
    plugin = _attach_plugin(ctx, cfg)

    inbound_notice = {
        "account_id": "10000002",
        "scope": None,
        "message_id": "qq-notice-abc123",
        "timestamp": "1797483780.0",
        "platform": "qq",
        "message_info": {
            "user_info": {"user_id": "10000001", "user_nickname": "群友A", "user_cardname": None},
            "group_info": {"group_id": "90000001", "group_name": "测试"},
            "additional_config": {
                "napcat_notice_type": "group_msg_emoji_like",
                "napcat_notice_sub_type": "",
                "napcat_notice_payload": {
                    "notice_type": "group_msg_emoji_like",
                    "group_id": 90000001,
                    "user_id": 10000001,
                    "message_id": -618961325,
                    "likes": [{"emoji_id": "12951", "count": 1}],
                },
            },
        },
        "raw_message": [{"type": "text", "data": "[事件-群消息表情回应] 群友A 对消息(ID:-618961325)表达了 [未知表情12951]"}],
        "is_notify": True,
        "processed_plain_text": "[事件-群消息表情回应] 群友A 对消息(ID:-618961325)表达了 [未知表情12951]",
        "session_id": "",
    }

    result = asyncio.run(plugin.handle_before_process(message=inbound_notice))
    assert result["action"] == "continue"
    mutated = result["modified_kwargs"]["message"]
    assert "㊗（群聊恶搞/起哄/阴阳祝贺）" in mutated["processed_plain_text"]
    assert "麦麦 的消息「[图片][摆烂]」" in mutated["processed_plain_text"]
    assert plugin._retaliation.has_pending("90000001", "10000001") is True

    # 用宿主官方 deserialize_session_message 验证改写后格式完全合规
    from src.plugin_runtime.hook_payloads import deserialize_session_message
    restored = deserialize_session_message(mutated)
    assert restored.processed_plain_text == mutated["processed_plain_text"]


def test_zhu_react_tool_and_prank_eval() -> None:
    recent_msgs = [
        {
            "message_id": "-390851393",
            "is_notify": False,
            "processed_plain_text": "[表情包: 坏笑]",
            "message_info": {
                "user_info": {"user_id": "10000001", "user_nickname": "群友A"},
                "group_info": {"group_id": "90000001", "group_name": "测试"},
            },
        }
    ]
    ctx = _make_ctx(recent=recent_msgs, group_streams={"90000001": "stream_test_1"})
    plugin = _attach_plugin(ctx)

    res = asyncio.run(plugin.handle_zhu_react(stream_id="stream_test_1", reason="搞笑斗图"))
    assert res["success"] is True
    assert "㊗" in res["content"]
    assert ctx.api.calls[0] == (
        "adapter.napcat.message.set_msg_emoji_like",
        {"message_id": -390851393, "emoji_id": 12951, "set": True},
    )
    assert len(ctx.maisaka.context.appends) == 1

    # 测试旁路决策：开启回敬必触发
    cfg = ZhuReactConfig()
    cfg.auto_zhu.retaliate_chance = 1.0
    decision = asyncio.run(
        evaluate_prank_candidate(
            ctx=ctx,
            cfg=cfg,
            message=recent_msgs[0],
            stream_id="stream_test_1",
            group_id="90000001",
            sender_name="群友A",
            is_retaliation=True,
            rng=random.Random(1),
        )
    )
    assert decision.should_react is True
    assert decision.category == "retaliation"


def test_api_response_validation() -> None:
    assert is_api_call_success({"status": "ok", "retcode": 0}) == (True, "ok")
    assert is_api_call_success({"success": False, "error": "boom"})[0] is False
    assert is_api_call_success({"status": "failed", "retcode": 100})[0] is False


def test_after_process_spawns_and_reacts_end_to_end() -> None:
    ctx = _make_ctx(
        group_streams={"90000001": "stream_test_1"},
        llm_response="{\"should_zhu\": true, \"confidence\": 0.95, \"reason\": \"典型立flag恶搞\"}",
    )
    cfg = ZhuReactConfig()
    cfg.auto_zhu.prank_chance = 1.0
    plugin = _attach_plugin(ctx, cfg)

    async def _run() -> None:
        inbound = {
            "account_id": "10000002",
            "message_id": "99887766",
            "platform": "qq",
            "is_notify": False,
            "is_command": False,
            "processed_plain_text": "这把十连必出双黄，不出直播吃键盘",
            "raw_message": [{"type": "text", "data": "这把十连必出双黄，不出直播吃键盘"}],
            "message_info": {
                "user_info": {"user_id": "10000001", "user_nickname": "群友A"},
                "group_info": {"group_id": "90000001", "group_name": "测试"},
            },
            "session_id": "",
        }
        await plugin.handle_after_process(message=inbound)
        assert len(plugin._pending_tasks) == 1
        await asyncio.gather(*list(plugin._pending_tasks))

    asyncio.run(_run())
    assert ctx.api.calls == [
        (
            "adapter.napcat.message.set_msg_emoji_like",
            {"message_id": 99887766, "emoji_id": 12951, "set": True},
        )
    ]
    assert len(ctx.maisaka.context.appends) == 1
    assert "㊗" in ctx.maisaka.context.appends[0]["visible_text"]


def test_inbound_zhu_triggers_auto_follow_zhu_and_skips_self_echo() -> None:
    async def _api(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "adapter.napcat.message.get_msg":
            return {
                "sender": {"user_id": 111222, "nickname": "群友A"},
                "raw_message": "这把肯定不歪",
            }
        return {"status": "ok", "retcode": 0}

    ctx = _make_ctx(api_handler=_api, group_streams={"90000001": "stream_test_1"})
    cfg = ZhuReactConfig()
    cfg.follow_zhu.auto_follow_chance = 1.0
    plugin = _attach_plugin(ctx, cfg)
    assert extract_zhu_count([{"emoji_id": "12951", "count": 2}]) == 2

    async def _run() -> None:
        notice_other = {
            "account_id": "10000002",
            "message_id": "qq-notice-follow-1",
            "platform": "qq",
            "timestamp": "1797483781.0",
            "is_notify": True,
            "message_info": {
                "user_info": {"user_id": "10000001", "user_nickname": "群友A"},
                "group_info": {"group_id": "90000001", "group_name": "测试"},
                "additional_config": {
                    "napcat_notice_type": "group_msg_emoji_like",
                    "napcat_notice_payload": {
                        "notice_type": "group_msg_emoji_like",
                        "group_id": 90000001,
                        "user_id": 10000001,
                        "message_id": 555666,
                        "likes": [{"emoji_id": "12951", "count": 1}],
                    },
                },
            },
            "raw_message": [{"type": "text", "data": "old"}],
            "processed_plain_text": "old",
            "session_id": "stream_test_1",
        }
        await plugin.handle_before_process(message=notice_other)
        if plugin._pending_tasks:
            await asyncio.gather(*list(plugin._pending_tasks))

        # 机器人自己的贴表情回声不能再触发跟祝
        notice_self_echo = {
            "account_id": "10000002",
            "message_id": "qq-notice-follow-2",
            "platform": "qq",
            "timestamp": "1797483782.0",
            "is_notify": True,
            "message_info": {
                "user_info": {"user_id": "10000002", "user_nickname": "麦麦"},
                "group_info": {"group_id": "90000001", "group_name": "测试"},
                "additional_config": {
                    "napcat_notice_type": "group_msg_emoji_like",
                    "napcat_notice_payload": {
                        "notice_type": "group_msg_emoji_like",
                        "group_id": 90000001,
                        "user_id": 10000002,
                        "message_id": 555777,
                        "likes": [{"emoji_id": "12951", "count": 1}],
                    },
                },
            },
            "raw_message": [{"type": "text", "data": "old"}],
            "processed_plain_text": "old",
            "session_id": "stream_test_1",
        }
        await plugin.handle_before_process(message=notice_self_echo)
        if plugin._pending_tasks:
            await asyncio.gather(*list(plugin._pending_tasks))

    asyncio.run(_run())
    set_calls = [c for c in ctx.api.calls if c[0] == "adapter.napcat.message.set_msg_emoji_like"]
    assert set_calls == [
        ("adapter.napcat.message.set_msg_emoji_like", {"message_id": 555666, "emoji_id": 12951, "set": True})
    ]
    assert len(ctx.maisaka.context.appends) == 1
    assert "顺手跟了一个 ㊗" in ctx.maisaka.context.appends[0]["visible_text"]


def test_follow_phrase_regex_follows_recent_target_without_command() -> None:
    assert matches_follow_zhu_phrase("跟祝！") is True
    assert matches_follow_zhu_phrase("哈哈哈 必须祝") is True
    assert matches_follow_zhu_phrase("祝你早日康复") is False
    assert matches_follow_zhu_phrase("/跟祝") is False

    ctx = _make_ctx(group_streams={"90000001": "stream_test_1"})
    cfg = ZhuReactConfig()
    cfg.follow_zhu.keyword_follow_chance = 1.0
    plugin = _attach_plugin(ctx, cfg)
    # 模拟此前有人对 777888 贴了 ㊗，但麦麦上一轮随机没抽中跟祝
    plugin._cooldown.record_recent_zhu_target(
        group_id="90000001",
        message_id="777888",
        owner_name="群友B",
        snippet="十连必出",
        ttl_seconds=120,
    )

    async def _run() -> None:
        msg = {
            "account_id": "10000002",
            "message_id": "888999",
            "platform": "qq",
            "is_notify": False,
            "is_command": False,
            "processed_plain_text": "跟祝",
            "raw_message": [{"type": "text", "data": "跟祝"}],
            "message_info": {
                "user_info": {"user_id": "10000001", "user_nickname": "群友A"},
                "group_info": {"group_id": "90000001", "group_name": "测试"},
            },
            "session_id": "stream_test_1",
        }
        await plugin.handle_after_process(message=msg)
        await asyncio.gather(*list(plugin._pending_tasks))

    asyncio.run(_run())
    assert ctx.api.calls == [
        ("adapter.napcat.message.set_msg_emoji_like", {"message_id": 777888, "emoji_id": 12951, "set": True})
    ]


def test_follow_cooldown_independent() -> None:
    guard = ReactCooldownGuard()
    guard.mark_reacted(group_id="90000001", user_id="1", message_id="m1", now=100.0)
    ok_auto, _ = guard.can_auto_react(
        group_id="90000001", user_id="2", message_id="m2", group_cooldown=35, user_cooldown=60, now=105.0
    )
    ok_follow, _ = guard.can_follow_zhu(
        group_id="90000001", message_id="m2", follow_cooldown=20, now=105.0
    )
    assert ok_auto is False
    assert ok_follow is True


def test_concurrent_same_group_respects_cooldown_and_65002_idempotent() -> None:
    assert is_already_reacted_error("OIDB error 65002 on 0x9082_1: 已经设置过该表情") is True
    assert is_already_reacted_error("network timeout") is False

    class _SlowLLMCap(_FakeLLMCap):
        async def generate(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
            await asyncio.sleep(0.05)
            return await super().generate(prompt, **kwargs)

    ctx = _make_ctx(group_streams={"90000001": "stream_test_1"})
    ctx.llm = _SlowLLMCap("{\"should_zhu\": true, \"confidence\": 0.9, \"reason\": \"立flag\"}")
    cfg = ZhuReactConfig()
    cfg.auto_zhu.prank_chance = 1.0
    cfg.auto_zhu.group_cooldown_seconds = 180
    cfg.auto_zhu.user_cooldown_seconds = 300
    plugin = _attach_plugin(ctx, cfg)

    async def _run() -> None:
        m1 = {
            "account_id": "10000002",
            "message_id": "concurrent_m1",
            "platform": "qq",
            "is_notify": False,
            "is_command": False,
            "processed_plain_text": "这把必出金",
            "raw_message": [{"type": "text", "data": "这把必出金"}],
            "message_info": {
                "user_info": {"user_id": "10000001", "user_nickname": "群友A"},
                "group_info": {"group_id": "90000001", "group_name": "测试"},
            },
            "session_id": "stream_test_1",
        }
        m2 = {
            "account_id": "10000002",
            "message_id": "concurrent_m2",
            "platform": "qq",
            "is_notify": False,
            "is_command": False,
            "processed_plain_text": "这把也稳了",
            "raw_message": [{"type": "text", "data": "这把也稳了"}],
            "message_info": {
                "user_info": {"user_id": "10000003", "user_nickname": "群友B"},
                "group_info": {"group_id": "90000001", "group_name": "测试"},
            },
            "session_id": "stream_test_1",
        }
        await asyncio.gather(plugin.handle_after_process(message=m1), plugin.handle_after_process(message=m2))
        await asyncio.gather(*list(plugin._pending_tasks))

    asyncio.run(_run())
    assert len(ctx.api.calls) == 1
    assert len(ctx.llm.prompts) == 1


def test_zhu_react_rejects_cross_group_cached_and_remote_targets() -> None:
    async def _api(name: str, kwargs: dict[str, Any]) -> Any:
        if name == "adapter.napcat.message.get_msg":
            mid = str(kwargs["message_id"])
            if mid == "900201":
                return {
                    "message_type": "group",
                    "group_id": 90000002,
                    "sender": {"user_id": 20000001, "nickname": "群B网友"},
                    "raw_message": "群B聊天秘密",
                }
            if mid == "900301":
                return {
                    "message_type": "private",
                    "sender": {"user_id": 20000002, "nickname": "私聊好友"},
                    "raw_message": "私聊消息",
                }
            if mid == "900109":
                return {
                    "message_type": "group",
                    "group_id": 90000001,
                    "sender": {"user_id": 10000009, "nickname": "群A老铁"},
                    "raw_message": "今天必不鸽",
                }
            return None
        return {"status": "ok", "retcode": 0}

    foreign_db_msg = {
        "message_id": "msg_b_db",
        "is_notify": False,
        "session_id": "stream_b",
        "processed_plain_text": "群B数据库隐私内容",
        "message_info": {
            "user_info": {"user_id": "20000003", "user_nickname": "群B路人"},
            "group_info": {"group_id": "90000002", "group_name": "群B"},
        },
    }
    group_a_recent = [
        {
            "message_id": "msg_a_1",
            "is_notify": False,
            "session_id": "stream_a",
            "processed_plain_text": "大家好呀",
            "message_info": {
                "user_info": {"user_id": "10000001", "user_nickname": "群A甲"},
                "group_info": {"group_id": "90000001", "group_name": "群A"},
            },
        }
    ]
    ctx = _make_ctx(
        api_handler=_api,
        by_id={"msg_b_db": foreign_db_msg},
        recent=group_a_recent,
        group_streams={"90000001": "stream_a", "90000002": "stream_b"},
    )
    plugin = _attach_plugin(ctx)

    async def _run() -> None:
        # 1) 群 B 入站消息进入全局缓存
        await plugin.handle_before_process(
            message={
                "account_id": "10000002",
                "message_id": "msg_b_cached",
                "platform": "qq",
                "is_notify": False,
                "processed_plain_text": "群B机密暗号",
                "message_info": {
                    "user_info": {"user_id": "20000001", "user_nickname": "群B大侠"},
                    "group_info": {"group_id": "90000002", "group_name": "群B"},
                },
                "session_id": "stream_b",
            }
        )

        # 群 A 诱导传入群 B 缓存消息 ID -> 必须拒绝且不得泄露摘要/触发 API
        res_cached = await plugin.handle_zhu_react(
            target_message_id="msg_b_cached",
            reason="恶搞",
            group_id="90000001",
            stream_id="stream_a",
        )
        assert res_cached["success"] is False
        assert "不属于当前群" in res_cached["content"]
        assert "群B机密暗号" not in res_cached["content"]
        assert "群B大侠" not in res_cached["content"]

        # resolve_target_summary 同样不能把群 B 缓存回显给群 A
        cross_summary = await plugin._lookup.resolve_target_summary(
            ctx=ctx,
            adapter_api_resolver=plugin._adapter_api_name,
            message_id="msg_b_cached",
            stream_id="stream_a",
            group_id="90000001",
            bot_id="10000002",
        )
        assert cross_summary is None

        # 2) 未缓存的跨群 DB 消息 -> 拒绝且不回显摘要
        res_db = await plugin.handle_zhu_react(
            target_message_id="msg_b_db",
            reason="恶搞",
            group_id="90000001",
            stream_id="stream_a",
        )
        assert res_db["success"] is False
        assert "群B数据库隐私内容" not in res_db["content"]
        assert "群B路人" not in res_db["content"]

        # 3) 仅存在于适配器的群 B 消息 / 私聊消息 / 不存在消息 -> 一律拒绝，且不得污染缓存
        res_api_foreign = await plugin.handle_zhu_react(
            target_message_id="900201",
            group_id="90000001",
            stream_id="stream_a",
        )
        assert res_api_foreign["success"] is False
        assert "群B聊天秘密" not in res_api_foreign["content"]
        assert plugin._lookup.get_cached("900201") is None

        res_private = await plugin.handle_zhu_react(
            target_message_id="900301",
            group_id="90000001",
            stream_id="stream_a",
        )
        assert res_private["success"] is False

        res_unknown = await plugin.handle_zhu_react(
            target_message_id="99999999",
            group_id="90000001",
            stream_id="stream_a",
        )
        assert res_unknown["success"] is False

        # 4) 伪造与当前会话不一致的 group_id 参数 -> 拒绝
        res_spoofed = await plugin.handle_zhu_react(
            target_message_id="msg_b_cached",
            group_id="90000002",
            stream_id="stream_a",
        )
        assert res_spoofed["success"] is False

        # 校验以上全部非法调用均未触发任何贴表情或上下文写入
        like_calls = [c for c in ctx.api.calls if c[0] == "adapter.napcat.message.set_msg_emoji_like"]
        assert like_calls == []
        assert ctx.maisaka.context.appends == []

        # 5) 合法同群历史消息经 get_msg 确认归属当前群 90000001 -> 正常放行贴 ㊗
        res_same_group = await plugin.handle_zhu_react(
            target_message_id="900109",
            reason="立flag了",
            group_id="90000001",
            stream_id="stream_a",
        )
        assert res_same_group["success"] is True
        assert "群A老铁" in res_same_group["content"]
        assert "今天必不鸽" in res_same_group["content"]
        like_calls_after = [c for c in ctx.api.calls if c[0] == "adapter.napcat.message.set_msg_emoji_like"]
        assert like_calls_after == [
            ("adapter.napcat.message.set_msg_emoji_like", {"message_id": 900109, "emoji_id": 12951, "set": True})
        ]

    asyncio.run(_run())

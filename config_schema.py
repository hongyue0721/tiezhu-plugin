"""Zhu React 插件的强类型配置模型。"""

from __future__ import annotations

from typing import Any

from maibot_sdk import Field, PluginConfigBase
from pydantic import field_validator

CONFIG_SCHEMA_VERSION = "1.0.0"


def _normalize_id_list(value: Any) -> list[str]:
    """将群号或用户 ID 列表归一化为去空白字符串列表，兼容 TOML 整数与单值。"""
    if value is None:
        return []
    if isinstance(value, (str, int)):
        value = [value]
    if not isinstance(value, (list, tuple, set)):
        return []
    normalized: list[str] = []
    for item in value:
        if item is None or isinstance(item, bool):
            continue
        text = str(item).strip()
        if text:
            normalized.append(text)
    return normalized


class PluginSection(PluginConfigBase):
    """插件基础设置。"""

    __ui_label__ = "插件基础"

    config_version: str = Field(
        default=CONFIG_SCHEMA_VERSION,
        description="配置 Schema 版本号",
        json_schema_extra={"disabled": True},
    )
    enabled: bool = Field(
        default=True,
        description="是否启用贴祝插件",
    )
    adapter_plugin_id: str = Field(
        default="",
        description="提供 adapter.napcat.* API 的适配器插件 ID，留空则由 Host 自动定位唯一提供方",
    )
    target_emoji_id: str = Field(
        default="12951",
        description="主动贴表情的目标 emoji_id，默认 12951 对应 Unicode ㊗",
    )
    group_whitelist: list[str] = Field(
        default_factory=list,
        description="群白名单；为空表示全部群启用，黑名单优先生效",
    )
    group_blacklist: list[str] = Field(
        default_factory=list,
        description="群黑名单；列表内的群完全跳过贴表情与回敬",
    )

    @field_validator("adapter_plugin_id", "target_emoji_id", mode="before")
    @classmethod
    def _normalize_str(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("group_whitelist", "group_blacklist", mode="before")
    @classmethod
    def _normalize_groups(cls, value: Any) -> list[str]:
        return _normalize_id_list(value)


class NoticeRewriteSection(PluginConfigBase):
    """贴表情通知解析与改写设置。"""

    __ui_label__ = "通知解析"

    enabled: bool = Field(
        default=True,
        description="是否把 group_msg_emoji_like 通知改写为可读表情含义与原消息摘要",
    )
    lookup_timeout_seconds: float = Field(
        default=2.5,
        ge=0.5,
        le=10.0,
        description="缓存未命中时反查原消息的超时时间（秒）",
    )
    include_meaning_hint: bool = Field(
        default=True,
        description="是否在通知文本里附带 ㊗ 等表情的群聊恶搞/起哄语义说明",
    )
    retaliation_window_seconds: int = Field(
        default=300,
        ge=0,
        le=3600,
        description="别人给机器人消息贴 ㊗ 后，触发高概率回敬的时间窗口（秒）",
    )


class AutoZhuSection(PluginConfigBase):
    """旁路恶搞识别与高概率贴 ㊗ 设置。"""

    __ui_label__ = "恶搞贴 ㊗ 策略"

    enabled: bool = Field(
        default=True,
        description="是否开启旁路观察群聊消息并在恶搞时高概率贴 ㊗",
    )
    prank_chance: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="检测到文本恶搞、整活、立 flag、抽象发言时贴 ㊗ 的概率",
    )
    meme_chance: float = Field(
        default=0.18,
        ge=0.0,
        le=1.0,
        description="群友发送沙雕/搞笑表情包或整活图片时贴 ㊗ 的概率",
    )
    retaliate_chance: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="对方刚给机器人贴过 ㊗ 后，再次冒泡时反手回贴 ㊗ 的概率",
    )
    group_cooldown_seconds: int = Field(
        default=180,
        ge=0,
        le=3600,
        description="同一群内旁路自动贴 ㊗ 的冷却时间（秒）",
    )
    user_cooldown_seconds: int = Field(
        default=300,
        ge=0,
        le=3600,
        description="同一群友被旁路自动贴 ㊗ 的最短间隔（秒）",
    )
    react_to_media: bool = Field(
        default=True,
        description="是否允许对群友发送的表情包和图片贴 ㊗",
    )
    use_llm_judge: bool = Field(
        default=True,
        description="是否使用轻量 LLM 结合上下文判定是否为恶搞/起哄场景（防止严肃场景误贴）",
    )
    llm_task: str = Field(
        default="utils",
        description="LLM 裁判使用的模型任务名，留空走系统默认",
    )
    llm_timeout_seconds: float = Field(
        default=8.0,
        ge=1.0,
        le=30.0,
        description="LLM 裁判单次请求超时时间（秒）",
    )
    context_history_limit: int = Field(
        default=6,
        ge=0,
        le=20,
        description="恶搞判定时参考的最近群消息条数",
    )
    record_to_context: bool = Field(
        default=True,
        description="贴 ㊗ 成功后是否把动作记录追加到 Maisaka 上下文",
    )

    @field_validator("llm_task", mode="before")
    @classmethod
    def _normalize_task(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()




class FollowZhuSection(PluginConfigBase):
    """自动跟祝（别人贴 ㊗ 或群友口语正则触发时概率跟贴）设置。"""

    __ui_label__ = "自动跟祝"

    enabled: bool = Field(
        default=True,
        description="是否在群友贴 ㊗ 或聊起跟祝时自动概率跟贴 ㊗",
    )
    auto_follow_chance: float = Field(
        default=0.42,
        ge=0.0,
        le=1.0,
        description="看到别人给消息贴 ㊗ 时，自动跟贴一个 ㊗ 的基础概率",
    )
    crowd_bonus_chance: float = Field(
        default=0.15,
        ge=0.0,
        le=0.5,
        description="同一条消息已有 2 人以上贴 ㊗ 时额外增加的凑热闹概率（总概率上限 0.95）",
    )
    follow_cooldown_seconds: int = Field(
        default=90,
        ge=0,
        le=3600,
        description="同群两次自动跟祝之间的最短冷却时间（秒）",
    )
    follow_own_message: bool = Field(
        default=True,
        description="当别人给机器人自己发的消息贴 ㊗ 起哄时，是否允许也跟着贴一个自嘲",
    )
    keyword_follow_chance: float = Field(
        default=0.68,
        ge=0.0,
        le=1.0,
        description="群聊自然口语正则命中『跟祝/祝了/必须祝』等时自动贴 ㊗ 的概率",
    )
    recent_target_ttl_seconds: int = Field(
        default=120,
        ge=10,
        le=600,
        description="记录群内最近刚被贴 ㊗ 消息的有效窗口（秒），供口语跟祝定位目标",
    )
    record_to_context: bool = Field(
        default=True,
        description="自动跟祝成功后是否写入 Maisaka 上下文",
    )


class ZhuReactConfig(PluginConfigBase):
    """Zhu React 插件完整配置模型。"""

    plugin: PluginSection = Field(default_factory=PluginSection)
    notice_rewrite: NoticeRewriteSection = Field(default_factory=NoticeRewriteSection)
    auto_zhu: AutoZhuSection = Field(default_factory=AutoZhuSection)
    follow_zhu: FollowZhuSection = Field(default_factory=FollowZhuSection)

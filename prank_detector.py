"""群聊恶搞/整活判定器与被贴 ㊗ 回敬跟踪器。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import random
import re
import time
from typing import Any, Mapping, Sequence

from .config_schema import ZhuReactConfig
from .message_lookup import truncate_summary

# 明确严肃、负向或求助场景词：命中后直接否决，防止在难过/求助/故障时错贴 ㊗
_SERIOUS_OR_NEGATIVE_KEYWORDS = (
    "生病", "发烧", "住院", "就医", "手术", "受伤", "去世", "葬礼", "悼念",
    "抑郁", "焦虑症", "自残", "自杀", "失恋", "分手", "离婚", "吵架",
    "真难过", "好难受", "很难过", "真的很痛", "急用", "救命", "帮帮忙",
    "对不起", "抱歉", "出车祸", "医院", "抢救",
)

# 立 flag / 倒霉吃瘪 / 恶搞迫害 / 凡尔赛炫耀等强整活信号
_PRANK_PATTERNS = (
    re.compile(r"(?:必出|必中|稳了|十连必|单抽出|绝不|再也不|绝对不|今天早睡|立个\s*flag)", re.IGNORECASE),
    re.compile(r"(?:大保底|又歪|吃保底|保底了|连跪|掉分|坐牢|输麻|寄了|凉了|白给|血亏|翻车|倒大霉)"),
    re.compile(r"(?:好抽象|太抽象|逆天|神人|绷不住|好活|整活|好怪|笑死|笑拉|乐死|乐子|草+|666)"),
    re.compile(r"(?:恭喜|祝你|祝贺|祝大|发大财|欧皇|偷渡|人机|笨蛋|傻宝|猪头)"),
)

# 群聊自然口语“跟祝”正则（无需斜杠命令，不拦截正常聊天，仅作高概率触发线索）
_FOLLOW_ZHU_PHRASE_RE = re.compile(
    r"(?:^|[\s，,。！!~])(?:跟祝|跟个祝|带我祝|一起祝|必须祝|祝了|祝一个|跟一发祝)(?:$|[\s！!~。，,])"
)

# 表情包/图片描述词里常见搞怪、吐槽、阴阳元素
_FUNNY_MEDIA_HINTS = (
    "滑稽", "嘲讽", "坏笑", "摆烂", "无语", "狗头", "抽象", "阴阳", "笑哭",
    "吃瓜", "得意", "摊手", "嫌弃", "鄙视", "摸鱼", "白眼", "裂开", "震惊",
    "大怨种", "斜眼笑", "搞怪", "沙雕", "发癫", "委屈", "猪", "呆滞", "偷笑",
)

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class PrankDecision:
    """恶搞判定输出。"""

    should_react: bool
    probability: float
    category: str
    reason: str
    used_llm: bool = False


class RetaliationTracker:
    """记录最近对机器人贴过 ㊗ 的群友，用于在短窗口内高概率回敬。"""

    def __init__(self, *, max_entries: int = 512) -> None:
        self._max_entries = max(32, int(max_entries))
        self._pending: dict[tuple[str, str], float] = {}

    def record(self, group_id: str, user_id: str, window_seconds: int, now: float | None = None) -> None:
        if window_seconds <= 0 or not group_id or not user_id:
            return
        ts = time.time() if now is None else now
        self.prune(ts)
        self._pending[(group_id, user_id)] = ts + window_seconds
        while len(self._pending) > self._max_entries:
            oldest_key = min(self._pending, key=lambda k: self._pending[k])
            self._pending.pop(oldest_key, None)

    def has_pending(self, group_id: str, user_id: str, now: float | None = None) -> bool:
        if not group_id or not user_id:
            return False
        ts = time.time() if now is None else now
        exp = self._pending.get((group_id, user_id))
        if exp is None:
            return False
        if exp <= ts:
            self._pending.pop((group_id, user_id), None)
            return False
        return True

    def consume(self, group_id: str, user_id: str) -> None:
        self._pending.pop((group_id, user_id), None)

    def prune(self, now: float | None = None) -> None:
        ts = time.time() if now is None else now
        expired = [k for k, exp in self._pending.items() if exp <= ts]
        for k in expired:
            self._pending.pop(k, None)

    def clear(self) -> None:
        self._pending.clear()


def has_media_content(message: Mapping[str, Any], text: str) -> bool:
    """判断消息是否含有表情包或图片。"""
    if "[表情包" in text or "[图片" in text:
        return True
    raw_segments = message.get("raw_message")
    if isinstance(raw_segments, Sequence) and not isinstance(raw_segments, (str, bytes)):
        for seg in raw_segments:
            if isinstance(seg, Mapping) and str(seg.get("type") or "").lower() in {"emoji", "image"}:
                return True
    return bool(message.get("is_emoji") or message.get("is_picture"))


def is_serious_or_negative(text: str) -> bool:
    """命中明确痛苦、悲伤、求助或故障词时拒绝贴 ㊗。"""
    if not text:
        return False
    lowered = text.lower()
    # “笑死我了”“笑崩了”属于搞笑语境，不拦截
    if "笑死" in lowered or "笑崩" in lowered:
        return any(kw in lowered for kw in _SERIOUS_OR_NEGATIVE_KEYWORDS if kw not in {"死了"})
    return any(kw in lowered for kw in _SERIOUS_OR_NEGATIVE_KEYWORDS)


def matches_follow_zhu_phrase(text: str) -> bool:
    """判断群友自然聊天中是否命中了“跟祝/祝了/必须祝”等口语正则。"""
    clean = str(text or "").strip()
    if not clean or clean.startswith("/"):
        return False
    return bool(_FOLLOW_ZHU_PHRASE_RE.search(clean))


def analyze_local_signals(
    *,
    text: str,
    is_media: bool,
    is_retaliation: bool,
    is_mentioned_bot: bool,
) -> tuple[bool, bool, str, str]:
    """执行零延迟本地特征提取。

    Returns:
        tuple[eligible, strong_hit, category, reason]
        - eligible: 是否值得继续（回敬 / 强恶搞信号 / 搞笑表情包 / 提及小岳互动）
        - strong_hit: 本地特征已非常明确，即使不依赖或 LLM 超时也可判定为恶搞
    """
    clean = str(text or "").strip()
    if is_retaliation:
        return True, True, "retaliation", "对方刚给机器人贴过 ㊗，适合反手回贴恶搞"

    if is_serious_or_negative(clean):
        return False, False, "serious", "命中严肃或负向语境保护词"

    if not clean and not is_media:
        return False, False, "empty", "消息无文本且无媒体"

    if clean.startswith("[事件-") or clean.startswith("/"):
        return False, False, "system_or_cmd", "跳过系统事件或命令"

    if matches_follow_zhu_phrase(clean):
        return True, True, "follow_phrase", "命中群聊口语『跟祝』正则，顺手跟贴 ㊗"

    for pat in _PRANK_PATTERNS:
        m = pat.search(clean)
        if m:
            return True, True, "prank_text", f"命中群聊恶搞/整活/立flag信号({m.group(0)})"

    if is_media:
        for hint in _FUNNY_MEDIA_HINTS:
            if hint in clean:
                return True, True, "funny_meme", f"命中搞笑/吐槽表情包标签({hint})"
        return True, False, "media", "群友发送了图片或表情包，需要结合氛围判断"

    if is_mentioned_bot and len(clean) >= 2:
        return True, False, "bot_tease", "在提及或互动机器人，交给上下文判断是否为调侃恶搞"

    # 短平快的无梗日常流水句（如“早上好”“在吗”）不浪费 LLM 裁判调用
    if "！" in clean or "?" in clean or "？" in clean or "~" in clean:
        if len(clean) <= 45:
            return True, False, "casual_exclaim", "语气活泼，交给上下文判断是否整活"

    return False, False, "plain_chat", "普通日常对话，不主动贴 ㊗"


def extract_llm_text(llm_result: Any) -> str:
    """从 SDK llm.generate 返回中提取文本内容。"""
    if isinstance(llm_result, Mapping):
        if llm_result.get("success") is False:
            return ""
        return str(
            llm_result.get("response")
            or llm_result.get("content")
            or llm_result.get("text")
            or ""
        ).strip()
    return str(llm_result or "").strip()


def parse_llm_prank_judgment(raw_text: str) -> tuple[bool, float, str] | None:
    """解析 LLM 裁判返回的 JSON 判决；失败返回 None。"""
    if not raw_text:
        return None
    candidate = raw_text.strip()
    m = _JSON_BLOCK_RE.search(candidate)
    if m:
        candidate = m.group(0)
    try:
        data = json.loads(candidate)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    raw_flag = data.get("should_zhu")
    if isinstance(raw_flag, str):
        should_zhu = raw_flag.strip().lower() in {"true", "1", "yes", "是"}
    else:
        should_zhu = bool(raw_flag)
    try:
        confidence = float(data.get("confidence", 0.7))
    except (TypeError, ValueError):
        confidence = 0.7
    confidence = max(0.0, min(1.0, confidence))
    reason = str(data.get("reason") or "").strip()[:60]
    return should_zhu, confidence, reason


def build_judge_prompt(
    *,
    sender_name: str,
    current_text: str,
    history_lines: Sequence[str],
    is_retaliation: bool,
    local_hint: str,
    bot_name: str = "麦麦",
) -> str:
    """构造轻量 LLM 恶搞场景裁判提示词。"""
    history_block = "\n".join(history_lines) if history_lines else "(暂无更多前置消息)"
    retaliate_line = (
        "特别提醒：该发送者刚刚给机器人的消息贴过 ㊗，这次很可能是互相整活回敬。\n"
        if is_retaliation
        else ""
    )
    return (
        "你是 QQ 群聊氛围判定器。在中文 QQ 群里，给一条消息贴『㊗（12951）』通常表示"
        "恶搞、起哄、阴阳祝贺、吐槽立 flag、吃瘪看热闹、或给搞笑/抽象表情包盖章。\n"
        f"请判断下面这条最新消息是否适合由群内机器人（{bot_name}）给它贴一个『㊗』：\n"
        "- 适合贴(true)：开玩笑、整活、抽象发言、立 flag、晒卡炫耀、吐槽迫害、搞笑表情包/斗图、互相恶搞回敬。\n"
        "- 禁止贴(false)：认真求助、生病难过、情绪低落、正式通知、吵架冲突、普通无梗问候（如单纯早安/询问正事）。\n\n"
        f"最近群聊上下文：\n{history_block}\n\n"
        f"当前待判消息：{sender_name}: {current_text}\n"
        f"本地初步线索：{local_hint}\n"
        f"{retaliate_line}"
        '只输出一行 JSON，不要输出其它解释，格式：{"should_zhu": true/false, "confidence": 0.0到1.0, "reason": "15字以内原因"}'
    )


async def evaluate_prank_candidate(
    *,
    ctx: Any,
    cfg: ZhuReactConfig,
    message: Mapping[str, Any],
    stream_id: str,
    group_id: str,
    sender_name: str,
    is_retaliation: bool,
    bot_name: str = "麦麦",
    rng: random.Random | None = None,
) -> PrankDecision:
    """综合本地规则、上下文与可选轻量 LLM，决定是否以高概率贴 ㊗。"""
    text = str(message.get("processed_plain_text") or "").strip()
    is_media = has_media_content(message, text)
    if is_media and not cfg.auto_zhu.react_to_media and not text.replace("[表情包]", "").replace("[图片]", "").strip():
        return PrankDecision(False, 0.0, "media_disabled", "已关闭媒体贴表情")

    is_mentioned = bool(message.get("is_mentioned") or message.get("is_at"))
    eligible, strong_hit, category, local_reason = analyze_local_signals(
        text=text,
        is_media=is_media,
        is_retaliation=is_retaliation,
        is_mentioned_bot=is_mentioned,
    )
    if not eligible:
        return PrankDecision(False, 0.0, category, local_reason)

    # 选出对应场景的基础概率
    if is_retaliation:
        base_prob = cfg.auto_zhu.retaliate_chance
    elif category == "follow_phrase":
        base_prob = cfg.follow_zhu.keyword_follow_chance
    elif is_media and category in {"media", "funny_meme"}:
        base_prob = cfg.auto_zhu.meme_chance
    else:
        base_prob = cfg.auto_zhu.prank_chance

    used_llm = False
    final_reason = local_reason

    # 强恶搞或明确回敬可直接走高概率，普通媒体/调侃走轻量 LLM 二次把关（避免正经场景误贴）
    should_call_llm = cfg.auto_zhu.use_llm_judge and (not is_retaliation) and (category != "follow_phrase")
    if should_call_llm:
        history_lines: list[str] = []
        if stream_id and cfg.auto_zhu.context_history_limit > 0:
            history_lines = await _fetch_recent_readable_lines(
                ctx=ctx,
                stream_id=stream_id,
                limit=cfg.auto_zhu.context_history_limit,
            )
        prompt = build_judge_prompt(
            sender_name=sender_name,
            current_text=truncate_summary(text or "[表情包/图片]", limit=120),
            history_lines=history_lines,
            is_retaliation=is_retaliation,
            local_hint=local_reason,
            bot_name=bot_name,
        )
        try:
            llm_kwargs: dict[str, Any] = {
                "temperature": 0.2,
                "max_tokens": 120,
            }
            if cfg.auto_zhu.llm_task:
                llm_kwargs["model"] = cfg.auto_zhu.llm_task
            llm_resp = await asyncio.wait_for(
                ctx.llm.generate(prompt, **llm_kwargs),
                timeout=cfg.auto_zhu.llm_timeout_seconds,
            )
            used_llm = True
            parsed = parse_llm_prank_judgment(extract_llm_text(llm_resp))
            if parsed is not None:
                llm_ok, confidence, llm_reason = parsed
                if not llm_ok:
                    return PrankDecision(
                        False,
                        0.0,
                        f"{category}_vetoed",
                        llm_reason or "LLM 判定当前不宜贴 ㊗",
                        used_llm=True,
                    )
                if llm_reason:
                    final_reason = llm_reason
                # 置信度很高时略微抬升命中率，不超过配置概率上限或 0.95
                if confidence >= 0.85:
                    base_prob = min(max(base_prob, 0.95), base_prob + 0.1)
            elif not strong_hit:
                return PrankDecision(
                    False,
                    0.0,
                    "llm_unparsed",
                    "LLM 判定结果不可解析且非强恶搞特征",
                    used_llm=True,
                )
        except Exception as exc:
            ctx.logger.debug("恶搞 LLM 裁判调用失败，按强规则兜底判断: %s", exc)
            if not strong_hit:
                return PrankDecision(False, 0.0, "llm_fallback_skip", f"LLM 超时或异常: {exc}")

    roller = rng or random
    if base_prob <= 0.0:
        return PrankDecision(False, 0.0, category, "配置概率为 0", used_llm=used_llm)
    if roller.random() > base_prob:
        return PrankDecision(
            False,
            base_prob,
            f"{category}_miss_roll",
            f"判定为恶搞但本轮概率未抽中(p={base_prob:.2f})",
            used_llm=used_llm,
        )

    return PrankDecision(True, base_prob, category, final_reason, used_llm=used_llm)


async def _fetch_recent_readable_lines(*, ctx: Any, stream_id: str, limit: int) -> list[str]:
    """拉取最近几条群聊记录供 LLM 裁判理解上下文。"""
    try:
        resp = await asyncio.wait_for(ctx.message.get_recent(chat_id=stream_id, limit=limit), timeout=3.0)
    except Exception:
        return []
    if not isinstance(resp, Mapping) or resp.get("success") is False:
        return []
    messages = resp.get("messages")
    if not isinstance(messages, list):
        return []
    lines: list[str] = []
    for item in messages[-limit:]:
        if not isinstance(item, Mapping):
            continue
        info = item.get("message_info")
        user_info = info.get("user_info") if isinstance(info, Mapping) else {}
        if not isinstance(user_info, Mapping):
            user_info = {}
        name = str(user_info.get("user_cardname") or user_info.get("user_nickname") or "群友").strip()
        txt = truncate_summary(str(item.get("processed_plain_text") or "").strip(), limit=60)
        if txt:
            lines.append(f"{name}: {txt}")
    return lines

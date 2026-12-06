"""
高置信度意图快速通道（B-② 时延优化模块）。

设计原则（严格遵循 PM 第四章 4 条意图边界，零 case_id 硬编码）：
1. 线上公网实测发现：如果每单都串行调两次大模型（B-② 意图识别 + B-⑤ 裁定生成），
   意图识别单独就要吃掉 ~2.0–3.0s 延迟和额外 Token；
2. 对于诉求词极明确、无多意图冲突的高置信度样本（如典型「超时」「柜门打不开」「洒漏」「噪音」），
   用轻量规则在 < 0.5ms 内直接定级并跳过第一次 LLM 调用；
3. 凡存在多类强信号冲突、表述模糊、或未命中的样本，一律返回 None，自动回落给 Qwen2.5-32B 大模型识别，
   保证「提速不掉精度」。
"""

from __future__ import annotations

from typing import Optional

from app.schemas import CockpitRequest, IntentType

# 每类意图的高置信度专属诉求信号（严格避开原因词和情绪词）
INTENT_PATTERNS: dict[IntentType, tuple[str, ...]] = {
    "超时催送": (
        "超时", "还没到", "到哪了", "晚点", "延误", "多久能到", "准时达",
        "显示送达", "乱点送达", "虚标", "没收到取件通知", "没收到取餐通知", "迟到",
    ),
    "取消与退款": (
        "取消", "退钱", "退款", "什么时候退", "退不退", "退回", "违约金", "原路退",
    ),
    "未收到餐": (
        "柜子里没有", "空的", "空柜", "拿到别人", "拿错", "被取走", "被别人拿",
        "清柜", "没见到餐", "没拿到餐", "贴错",
    ),
    "餐品洒漏": (
        "洒了", "撒了", "洒漏", "漏汤", "漏了", "破损", "压扁", "变形",
        "浸湿", "打翻", "混在一起", "全洒", "漏出",
    ),
    "取餐柜异常": (
        "打不开", "黑屏", "没反应", "手机尾号", "取餐码", "找不到柜",
        "找不到取餐柜", "冒烟", "漏电", "焦糊", "卡死", "断电", "开不了",
    ),
    "赔付与费用争议": (
        "只赔", "赔太少", "门槛券", "满20减", "满30减", "配送费为什么",
        "包装费", "少退了", "扣多了", "差额", "补差", "再补", "不接受这个赔付",
    ),
    "重复投诉与催办": (
        "昨天", "上次", "24小时", "工单", "催办", "没人联系", "没人回",
        "反馈了", "好几次了", "升级投诉",
    ),
    "其他 / 无法归类": (
        "噪音", "太吵", "拍到我家", "隐私", "偷拍", "小程序打不开", "白屏", "闪退",
    ),
}

# 允许在「超时催送」中作为附属诉求共存的词（按 PM 边界：超时顺带问赔多少仍归「超时催送」）
TIMEOUT_SECONDARY_WORDS = ("怎么赔", "赔多少", "赔不赔", "赔点券", "免单", "补偿")


def try_fast_classify_intent(
    request: CockpitRequest,
) -> Optional[tuple[IntentType, float, list[IntentType]]]:
    """
    尝试 < 0.5ms 高置信度快速判意图。
    返回 (intent, confidence, secondary_intents)；若存在歧义或未命中则返回 None 交由 LLM 识别。
    """
    full_text = " ".join(t.text for t in request.customer_turns)
    if request.agent_note:
        full_text += " " + request.agent_note

    hits: dict[IntentType, list[str]] = {}
    for intent, keywords in INTENT_PATTERNS.items():
        matched = [kw for kw in keywords if kw in full_text]
        if matched:
            hits[intent] = matched

    if not hits:
        return None

    # 场景 1：仅命中唯一一类强信号 -> 直接放行（高置信 0.94）
    if len(hits) == 1:
        only_intent = next(iter(hits))
        sec: list[IntentType] = []
        if only_intent == "超时催送" and any(w in full_text for w in TIMEOUT_SECONDARY_WORDS):
            sec.append("赔付与费用争议")
        return only_intent, 0.94, sec

    # 场景 2：紧急安全险情（冒烟/漏电/焦糊）或范围外明确诉求（噪音/隐私/白屏）优先级绝对确定
    if "取餐柜异常" in hits and any(k in full_text for k in ("冒烟", "漏电", "焦糊")):
        return "取餐柜异常", 0.98, []
    if "其他 / 无法归类" in hits and len(hits["其他 / 无法归类"]) >= 1:
        # 若顾客核心在抱怨噪音/隐私/小程序故障且未提洒漏/丢餐，直接归范围外
        if not ({"餐品洒漏", "未收到餐", "取餐柜异常"} & set(hits.keys())):
            return "其他 / 无法归类", 0.93, []

    # 场景 3：存在「取消」强信号且问扣款/退券/不赔券（非单纯配送费争议）-> 归「取消与退款」
    if "取消与退款" in hits and set(hits.keys()) == {"取消与退款", "赔付与费用争议"}:
        if "取消" in full_text and "配送费" not in full_text:
            return "取消与退款", 0.91, ["赔付与费用争议"]

    # 场景 4：其余多类冲突/模糊样本全部交回 Qwen2.5-32B 大模型深度理解，绝不硬猜
    return None

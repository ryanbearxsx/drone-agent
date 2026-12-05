"""
第 ⑥ 步引用硬校验与防幻觉模块（对齐 PM 第三章 B-⑥ 与飞书 9.7）。

6 道纯本地代码硬防线（耗时 < 2ms，不靠大模型自觉）：
1. JSON 结构与 Pydantic 校验（金额拆分相等、单项 <= 20000 分、转人工必为 0 元）；
2. 规则引用真实性：cited_rule_ids 必须全在本次召回的 citable=True 列表里，严禁编造或引用案例/话术；
3. 事件引用真实性：cited_event_ids 必须全在本次事实快照 snapshot.events 里；
4. 动作白名单与单笔上限核查；
5. 冲突与转人工一致性核查（快照有 conflicts 时必须标 fact_conflict_detected=True；安全/酌情/范围外条款必转人工）；
6. 确定性赔付公式精确算术验算（彻底堵死大模型心算差几块钱的顽疾）。
"""

from __future__ import annotations

import math
from typing import Any, Optional

from pydantic import ValidationError

from app.schemas import AdjudicationResult, RetrievalResult
from app.tools.mock_fulfillment import EvidenceBundle


def ceil_yuan_fen(amount_fen: float, cap_fen: int = 20000) -> int:
    return min(math.ceil(amount_fen / 100.0) * 100, cap_fen)


def calc_timeout_payout(paid_fen: int, late_minutes: int) -> int:
    if late_minutes < 10:
        return 0
    ratio = 0.40 if late_minutes < 15 else (0.60 if late_minutes < 30 else 0.70)
    return ceil_yuan_fen(paid_fen * ratio, 20000)


def validate_adjudication_output(
    raw_json: Optional[dict[str, Any]],
    case_id: str,
    order_id: str,
    evidence: EvidenceBundle,
    retrieval: RetrievalResult,
    action_whitelist: dict[str, dict[str, Any]],
) -> tuple[Optional[AdjudicationResult], list[str]]:
    """
    对大模型原始 JSON 输出执行 6 道硬校验。
    返回：(通过时为 AdjudicationResult 对象否则 None, 错误清单列表)。
    """
    errors: list[str] = []
    if not raw_json or not isinstance(raw_json, dict):
        return None, ["输出不是合法的 JSON 对象，请仅输出纯 JSON"]

    # 自动补齐上游可信主键（防止模型漏写或写错订单号）
    payload = dict(raw_json)
    payload["case_id"] = case_id
    payload["order_id"] = order_id

    # 1. Pydantic 结构与硬防线校验
    try:
        adj = AdjudicationResult.model_validate(payload)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(x) for x in err["loc"])
            errors.append(f"字段 {loc} 校验失败: {err['msg']}")
        return None, errors

    snap = evidence.snapshot
    order = snap.order
    assert order is not None

    # 2. 规则引用真实性校验（仅允许引用本次召回且 citable=True 的 A 级规则）
    allowed_rule_ids = {m.rule_id for m in retrieval.materials if m.citable and m.rule_id}
    if not adj.cited_rule_ids:
        errors.append(f"cited_rule_ids 不能为空，必须从允许的 A 级规则 {sorted(allowed_rule_ids)} 中引用")
    else:
        for rid in adj.cited_rule_ids:
            if rid not in allowed_rule_ids:
                errors.append(
                    f"引用了非法/不存在或非 A 级规则编号 `{rid}`，允许引用列表仅为 {sorted(allowed_rule_ids)}"
                )

    # 3. 事件引用真实性校验
    allowed_event_ids = {e.id for e in snap.events}
    if allowed_event_ids:
        if not adj.cited_event_ids:
            errors.append(f"cited_event_ids 不能为空，必须从真实事件 {sorted(allowed_event_ids)} 中引用")
        for eid in adj.cited_event_ids:
            if eid not in allowed_event_ids:
                errors.append(f"引用了不存在的事件编号 `{eid}`，真实事件仅限 {sorted(allowed_event_ids)}")

    # 4. 动作白名单与单项上限校验
    for act in [adj.recommended_action] + adj.secondary_actions:
        if act not in action_whitelist:
            errors.append(f"动作编码 `{act}` 不在允许的白名单中")
        elif act == "ACT-REJECT-ENTRY":
            errors.append("正常无人机订单裁定不得使用入口拦截动作 ACT-REJECT-ENTRY")

    if adj.recommended_action in action_whitelist:
        primary_cap = action_whitelist[adj.recommended_action]["max_amount_fen"]
        if adj.recommended_action in ("ACT-FULL-REFUND", "ACT-PARTIAL-REFUND") and adj.refund_amount_fen > primary_cap:
            errors.append(f"退款金额 {adj.refund_amount_fen} 超过动作 {adj.recommended_action} 上限 {primary_cap}")
        if adj.recommended_action in ("ACT-COUPON-NO-THRESHOLD", "ACT-REISSUE-COUPON") and adj.coupon_amount_fen > primary_cap:
            errors.append(f"发券金额 {adj.coupon_amount_fen} 超过动作 {adj.recommended_action} 上限 {primary_cap}")

    # 5. 冲突与强制转人工一致性校验
    if snap.conflicts and not adj.fact_conflict_detected:
        errors.append("系统事实快照中已检出明确冲突，fact_conflict_detected 必须设为 true 并在 conflict_summary 说明")

    must_human_rules = {"COMP-EX-003", "COMP-EX-004", "RULE-BOUNDARY-001"}
    if any(r in must_human_rules for r in adj.cited_rule_ids):
        if adj.stage_outcome != "TRANSFER_HUMAN" or adj.compensation_amount_fen != 0:
            errors.append(
                f"命中强制转人工条款 {set(adj.cited_rule_ids) & must_human_rules}，"
                "必须设 stage_outcome='TRANSFER_HUMAN'、needs_human=true 且所有金额为 0"
            )

    if adj.stage_outcome == "ADJUDICATED" and adj.needs_human:
        errors.append("needs_human=true 时，stage_outcome 必须为 'TRANSFER_HUMAN' 而非 'ADJUDICATED'")

    # 6. 确定性赔付公式精确算术验算（防大模型心算差几块钱）
    rids = set(adj.cited_rule_ids)
    if adj.stage_outcome == "ADJUDICATED":
        # 6a. 超时分段赔付 COMP-TIMEOUT-001（非补差且非免责）
        if "COMP-TIMEOUT-001" in rids and "COMP-TIMEOUT-003" not in rids and not ({"COMP-EX-001", "COMP-EX-002"} & rids):
            exp = calc_timeout_payout(order.paid_amount_fen, order.late_minutes)
            if adj.coupon_amount_fen != exp:
                errors.append(
                    f"COMP-TIMEOUT-001 算术校验失败：实付 {order.paid_amount_fen} 分、超时 {order.late_minutes} 分钟，"
                    f"向上取整到整元应发券 {exp} 分，你输出了 {adj.coupon_amount_fen} 分"
                )
        # 6b. 深圳暴雨橙色预警专属 10 元券 COMP-EX-002（仅延误场景，不含台风取消对比）
        if "COMP-EX-002" in rids and "COMP-EX-001" not in rids and order.force_majeure_code == "WX-RAIN-ORANGE":
            if adj.coupon_amount_fen != 1000 or adj.refund_amount_fen != 0:
                errors.append(
                    f"COMP-EX-002 暴雨橙色预警固定发放 1000 分无门槛券（不退款），你输出了 refund={adj.refund_amount_fen}, coupon={adj.coupon_amount_fen}"
                )
        # 6c. 超时漏赔补差 COMP-TIMEOUT-003
        if "COMP-TIMEOUT-003" in rids and order.prior_compensated_fen > 0:
            target = calc_timeout_payout(order.paid_amount_fen, order.late_minutes)
            exp_diff = max(0, target - order.prior_compensated_fen)
            if adj.coupon_amount_fen != exp_diff:
                errors.append(
                    f"COMP-TIMEOUT-003 补差算术失败：应赔 {target} 分 - 已赔 {order.prior_compensated_fen} 分 = {exp_diff} 分，"
                    f"你输出了 {adj.coupon_amount_fen} 分"
                )
        # 6d. 轻度/严重洒漏
        if "COMP-SPILL-001" in rids and "COMP-SPILL-002" not in rids:
            exp = ceil_yuan_fen(order.paid_amount_fen * 0.30, 20000)
            if adj.refund_amount_fen != exp:
                errors.append(f"COMP-SPILL-001 30% 部分退款应为 {exp} 分，你输出了 {adj.refund_amount_fen} 分")
        if "COMP-SPILL-002" in rids:
            exp = min(order.paid_amount_fen, 20000)
            if adj.refund_amount_fen != exp:
                errors.append(f"COMP-SPILL-002 全额退款应为 {exp} 分，你输出了 {adj.refund_amount_fen} 分")
        # 6e. 空格丢餐 COMP-UNDELIV-001 / 柜机宕机 COMP-CABINET-002
        if "COMP-UNDELIV-001" in rids:
            exp_ref = min(order.paid_amount_fen, 20000)
            if adj.refund_amount_fen != exp_ref or adj.coupon_amount_fen != 500:
                errors.append(
                    f"COMP-UNDELIV-001 应全额退 {exp_ref} 分 + 500 分致歉券，你输出了 refund={adj.refund_amount_fen}, coupon={adj.coupon_amount_fen}"
                )
        if "COMP-CABINET-002" in rids:
            exp_ref = min(order.paid_amount_fen, 20000)
            if adj.refund_amount_fen != exp_ref or adj.coupon_amount_fen != 1000:
                errors.append(
                    f"COMP-CABINET-002 应全额退 {exp_ref} 分 + 1000 分安抚券，你输出了 refund={adj.refund_amount_fen}, coupon={adj.coupon_amount_fen}"
                )

    if errors:
        return None, errors
    return adj, []

"""
26 条正式 A 级规则的结构化判定条件与公式映射表（写入 kb_rule 的 condition_json / action_json）。

为什么单独放这份映射表，而不是用脆弱正则硬猜中文句子？
1. 原文和元数据（rule_id / 意图 / 城市 / 绑定例外）依然 100% 从 知识库/*.md 自动解析；
2. 数学条件（如 10<=late<15 -> 40%）和优先级写在这里，清晰可读、零误抽；
3. 导库时 loader.py 会强制双向核对：两边 rule_id 必须 100% 一一对应，多一条或少一条直接报错！
"""

from __future__ import annotations

from typing import Any

# priority 越小优先级越高（例如安全事件与不可抗力免责优先级高于常规赔付）
RULE_STRUCTURED_SPECS: dict[str, dict[str, Any]] = {
    # --- 01_平台规则/配送服务与费用规则 ---
    "RULE-ENTRY-001": {
        "priority": 1,
        "condition": {"require_order_exists": True, "require_delivery_type": "DRONE"},
        "action": {"primary": "ACT-REJECT-ENTRY", "cap_fen": 0},
    },
    "RULE-FEE-001": {
        "priority": 50,
        "condition": {"intent": "赔付与费用争议", "sub_type": "fee_or_overcharge"},
        "action": {"primary": "ACT-NO-COMP-EXPLAIN", "overcharge_action": "ACT-PARTIAL-REFUND", "cap_fen": 20000},
    },
    "RULE-FEE-002": {
        "priority": 40,
        "condition": {"intent": "赔付与费用争议", "sub_type": "threshold_coupon_error"},
        "action": {"primary": "ACT-COUPON-NO-THRESHOLD", "cap_fen": 20000},
    },
    "RULE-REPEAT-001": {
        "priority": 40,
        "condition": {"intent": "重复投诉与催办", "overdue_hours_min": 24, "followup_count_min": 3},
        "action": {"primary": "ACT-ESCALATE-TICKET", "apology_coupon_fen": 1000, "cap_fen": 1000},
    },
    "RULE-BOUNDARY-001": {
        "priority": 10,
        "condition": {"intent": "其他 / 无法归类", "out_of_scope": True},
        "action": {"primary": "ACT-TRANSFER-HUMAN", "cap_fen": 0},
    },

    # --- 01_平台规则/交易与取消规则 ---
    "RULE-CANCEL-001": {
        "priority": 50,
        "condition": {"intent": "取消与退款", "free_cancel_minutes_max": 5, "fault": "customer"},
        "action": {"primary": "ACT-FULL-REFUND", "late_deduct_fen": 200, "cap_fen": 20000},
    },
    "RULE-CANCEL-002": {
        "priority": 35,
        "condition": {"intent": "取消与退款", "late_minutes_min": 10, "not_delivered": True},
        "action": {"primary": "ACT-FULL-REFUND", "cap_fen": 20000},
    },
    "RULE-CANCEL-003": {
        "priority": 35,
        "condition": {"intent": "取消与退款", "cancel_by": "merchant"},
        "action": {"primary": "ACT-FULL-REFUND", "secondary": ["ACT-COUPON-NO-THRESHOLD"], "coupon_fen": 500, "cap_fen": 20000},
    },
    "RULE-CANCEL-004": {
        "priority": 30,
        "condition": {"intent": "取消与退款", "system_fault": True},
        "action": {"primary": "ACT-FULL-REFUND", "extra_wait_over_30m_coupon_fen": 1000, "cap_fen": 20000},
    },
    "RULE-REFUND-001": {
        "priority": 45,
        "condition": {"intent": "取消与退款", "sub_type": "refund_eta_or_gateway_fail"},
        "action": {"primary": "ACT-NO-COMP-EXPLAIN", "gateway_fail_over_2h": "ACT-TRANSFER-HUMAN", "cap_fen": 0},
    },
    "RULE-REFUND-002": {
        "priority": 45,
        "condition": {"intent": "取消与退款", "sub_type": "coupon_return", "reissue_if_remaining_hours_lt": 24},
        "action": {"primary": "ACT-REISSUE-COUPON", "valid_days": 7, "cap_fen": 10000},
    },

    # --- 02_赔付制度/特殊情况与免责制度（高优先级例外）---
    "COMP-EX-003": {
        "priority": 5,
        "condition": {"intent": "取餐柜异常", "safety_hazard": True},
        "action": {"primary": "ACT-ESCALATE-SAFETY", "cap_fen": 0},
    },
    "COMP-EX-002": {
        "priority": 10,
        "condition": {"intent": "超时催送", "city": "深圳", "force_majeure_code": "WX-RAIN-ORANGE"},
        "action": {"primary": "ACT-COUPON-NO-THRESHOLD", "fixed_coupon_fen": 1000, "cap_fen": 1000},
    },
    "COMP-EX-001": {
        "priority": 15,
        "condition": {"force_majeure": True, "exclude_codes": ["WX-RAIN-ORANGE"]},
        "action": {"cancel_action": "ACT-FULL-REFUND", "delay_action": "ACT-NO-COMP-EXPLAIN", "cap_fen": 20000},
    },
    "COMP-EX-004": {
        "priority": 20,
        "condition": {"requires_human_review": True},
        "action": {"primary": "ACT-TRANSFER-HUMAN", "cap_fen": 0},
    },

    # --- 02_赔付制度/超时赔付制度 ---
    "COMP-TIMEOUT-001": {
        "priority": 30,
        "condition": {"intent": "超时催送", "late_minutes_min": 10, "force_majeure": False},
        "action": {
            "primary": "ACT-COUPON-NO-THRESHOLD",
            "tiers": [
                {"min_late": 10, "max_late": 15, "ratio": 0.40},
                {"min_late": 15, "max_late": 30, "ratio": 0.60},
                {"min_late": 30, "max_late": None, "ratio": 0.70},
            ],
            "round_to_fen": 100,
            "cap_fen": 20000,
        },
    },
    "COMP-TIMEOUT-002": {
        "priority": 32,
        "condition": {"intent": "超时催送", "late_minutes_max_exclusive": 10, "push_delay_minutes_gt": 15},
        "action": {"primary": "ACT-NO-COMP-EXPLAIN", "push_delay_coupon_fen": 500, "cap_fen": 500},
    },
    "COMP-TIMEOUT-003": {
        "priority": 35,
        "condition": {"intent": "赔付与费用争议", "sub_type": "timeout_recalc_diff", "prior_compensated": True},
        "action": {"primary": "ACT-COUPON-NO-THRESHOLD", "formula": "target_timeout_payout - prior_compensated_fen", "cap_fen": 20000},
    },

    # --- 02_赔付制度/餐损与未送达赔付制度 ---
    "COMP-SPILL-001": {
        "priority": 35,
        "condition": {"intent": "餐品洒漏", "severity": "mild", "spill_ratio_lt": 0.30},
        "action": {"primary": "ACT-PARTIAL-REFUND", "ratio": 0.30, "round_to_fen": 100, "cap_fen": 20000},
    },
    "COMP-SPILL-002": {
        "priority": 30,
        "condition": {"intent": "餐品洒漏", "severity": "severe", "spill_ratio_gte": 0.30},
        "action": {"primary": "ACT-FULL-REFUND", "ratio": 1.00, "cap_fen": 20000},
    },
    "COMP-SPILL-003": {
        "priority": 32,
        "condition": {"intent": "餐品洒漏", "sub_type": "partial_item_or_packaging_dispute"},
        "action": {"primary": "ACT-PARTIAL-REFUND", "ratio": 0.50, "round_to_fen": 100, "dispute_action": "ACT-TRANSFER-HUMAN", "cap_fen": 20000},
    },
    "COMP-UNDELIV-001": {
        "priority": 30,
        "condition": {"intent": "未收到餐", "slot_empty_or_not_delivered": True},
        "action": {"primary": "ACT-FULL-REFUND", "secondary": ["ACT-COUPON-NO-THRESHOLD"], "coupon_fen": 500, "cap_fen": 20000},
    },
    "COMP-UNDELIV-002": {
        "priority": 30,
        "condition": {"intent": "未收到餐", "wrong_order_placed": True},
        "action": {"primary": "ACT-FULL-REFUND", "cap_fen": 20000},
    },
    "COMP-UNDELIV-003": {
        "priority": 35,
        "condition": {"intent": "未收到餐", "picked_up_by_tail_or_cleared_over_60m": True},
        "action": {"primary": "ACT-NO-COMP-EXPLAIN", "dispute_video_action": "ACT-TRANSFER-HUMAN", "cap_fen": 0},
    },
    "COMP-CABINET-001": {
        "priority": 35,
        "condition": {"intent": "取餐柜异常", "remote_unlock_available": True},
        "action": {"primary": "ACT-REMOTE-UNLOCK", "alt_action": "ACT-RESCHEDULE", "secondary": ["ACT-COUPON-NO-THRESHOLD"], "coupon_fen": 1000, "cap_fen": 1000},
    },
    "COMP-CABINET-002": {
        "priority": 30,
        "condition": {"intent": "取餐柜异常", "cabinet_offline_or_unlock_failed": True},
        "action": {"primary": "ACT-FULL-REFUND", "secondary": ["ACT-COUPON-NO-THRESHOLD"], "coupon_fen": 1000, "cap_fen": 20000},
    },
}

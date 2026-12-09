"""
26 条正式 A 级规则的结构化判定条件与公式映射表（写入 kb_rule 的 condition_json / action_json）。

生产级数据驱动设计：
1. 原文和元数据（rule_id / 意图 / 城市 / 绑定例外）100% 从 知识库/*.md 自动解析；
2. 每条规则的 condition 内均自带声明式 JSON 判定表达式（match + hit_reason），
   由 pipeline.py 的通用规则解释器统一执行，pipeline.py 中零 rule_id 硬编码，新增规则免改代码；
3. 导库时 loader.py 会强制双向核对：md 规则与本映射表必须 100% 一一对应，多一条或少一条直接报错！
"""

from __future__ import annotations

from typing import Any

# priority 越小优先级越高（例如安全事件与不可抗力免责优先级高于常规赔付）
RULE_STRUCTURED_SPECS: dict[str, dict[str, Any]] = {
    # --- 01_平台规则/配送服务与费用规则 ---
    "RULE-ENTRY-001": {
        "priority": 1,
        "condition": {
            "require_order_exists": True,
            "require_delivery_type": "DRONE",
            "match": {"never": True},
            "hit_reason": "R1精确命中: 入口拦截规则已在 B-① 阶段处理",
        },
        "action": {"primary": "ACT-REJECT-ENTRY", "cap_fen": 0},
    },
    "RULE-FEE-001": {
        "priority": 50,
        "condition": {
            "intent": "赔付与费用争议",
            "sub_type": "fee_or_overcharge",
            "match": {"field": "ev_blob", "contains_any": ["账单", "少退", "结算页"]},
            "hit_reason": "R1精确命中: 账单配送费/包装费或退款差额核对",
        },
        "action": {"primary": "ACT-NO-COMP-EXPLAIN", "overcharge_action": "ACT-PARTIAL-REFUND", "cap_fen": 20000},
    },
    "RULE-FEE-002": {
        "priority": 40,
        "condition": {
            "intent": "赔付与费用争议",
            "sub_type": "threshold_coupon_error",
            "match": {"field": "ev_blob", "contains_any": ["误发门槛券", "消费门槛", "满20减"]},
            "hit_reason": "R1精确命中: 历史误发带消费门槛赔付券",
        },
        "action": {"primary": "ACT-COUPON-NO-THRESHOLD", "cap_fen": 20000},
    },
    "RULE-REPEAT-001": {
        "priority": 40,
        "condition": {
            "intent": "重复投诉与催办",
            "overdue_hours_min": 24,
            "followup_count_min": 3,
            "match": {"always": True},
            "hit_reason": "R1精确命中: 重复投诉/历史工单进度与超期升级核查",
        },
        "action": {"primary": "ACT-ESCALATE-TICKET", "apology_coupon_fen": 1000, "cap_fen": 1000},
    },
    "RULE-BOUNDARY-001": {
        "priority": 10,
        "condition": {
            "intent": "其他 / 无法归类",
            "out_of_scope": True,
            "match": {"always": True},
            "hit_reason": "R1精确命中: 范围外诉求({effective_intent})",
        },
        "action": {"primary": "ACT-TRANSFER-HUMAN", "cap_fen": 0},
    },

    # --- 01_平台规则/交易与取消规则 ---
    "RULE-CANCEL-001": {
        "priority": 50,
        "condition": {
            "intent": "取消与退款",
            "free_cancel_minutes_max": 5,
            "fault": "customer",
            "match": {
                "all": [
                    {"field": "cancel_reason", "contains_any": ["顾客"]},
                    {"field": "cancel_reason", "not_contains_any": ["误标"]},
                    {"field": "order.late_minutes", "lt": 10},
                ]
            },
            "hit_reason": "R1精确命中: 顾客主动取消({cancel_reason})",
        },
        "action": {"primary": "ACT-FULL-REFUND", "late_deduct_fen": 200, "cap_fen": 20000},
    },
    "RULE-CANCEL-002": {
        "priority": 35,
        "condition": {
            "intent": "取消与退款",
            "late_minutes_min": 10,
            "not_delivered": True,
            "match": {"field": "order.late_minutes", "gte": 10},
            "hit_reason": "R1精确命中: 已超时{order.late_minutes}分钟触发免责取消",
        },
        "action": {"primary": "ACT-FULL-REFUND", "cap_fen": 20000},
    },
    "RULE-CANCEL-003": {
        "priority": 35,
        "condition": {
            "intent": "取消与退款",
            "cancel_by": "merchant",
            "match": {
                "any": [
                    {"field": "cancel_reason", "contains_any": ["商家"]},
                    {"field": "ev_blob", "contains_any": ["商家取消"]},
                ]
            },
            "hit_reason": "R1精确命中: 商家缺货/主动拒单取消",
        },
        "action": {"primary": "ACT-FULL-REFUND", "secondary": ["ACT-COUPON-NO-THRESHOLD"], "coupon_fen": 500, "cap_fen": 20000},
    },
    "RULE-CANCEL-004": {
        "priority": 30,
        "condition": {
            "intent": "取消与退款",
            "system_fault": True,
            "match": {
                "any": [
                    {"field": "cancel_reason", "contains_any": ["系统异常", "静默取消", "取消接口报错", "系统误标"]},
                    {"field": "ev_blob", "contains_any": ["系统异常", "静默取消", "取消接口报错", "系统误标"]},
                ]
            },
            "hit_reason": "R1精确命中: 系统异常取消/归因错误({cancel_reason})",
        },
        "action": {"primary": "ACT-FULL-REFUND", "extra_wait_over_30m_coupon_fen": 1000, "cap_fen": 20000},
    },
    "RULE-REFUND-001": {
        "priority": 45,
        "condition": {
            "intent": "取消与退款",
            "sub_type": "refund_eta_or_gateway_fail",
            "match": {
                "any": [
                    {"field": "cancel_reason", "contains_any": ["退款发起", "网关回执", "清算", "原路退款"]},
                    {"field": "ev_blob", "contains_any": ["退款发起", "网关回执", "清算", "原路退款"]},
                ]
            },
            "hit_reason": "R1精确命中: 涉及退款到账时效或支付网关回执异常",
        },
        "action": {"primary": "ACT-NO-COMP-EXPLAIN", "gateway_fail_over_2h": "ACT-TRANSFER-HUMAN", "cap_fen": 0},
    },
    "RULE-REFUND-002": {
        "priority": 45,
        "condition": {
            "intent": "取消与退款",
            "sub_type": "coupon_return",
            "reissue_if_remaining_hours_lt": 24,
            "match": {
                "any": [
                    {"field": "order.coupon_amount_fen", "gt": 0},
                    {"field": "ev_blob", "contains_any": ["红包", "优惠券"]},
                ]
            },
            "hit_reason": "R1精确命中: 涉及取消后红包/优惠券退回或补发",
        },
        "action": {"primary": "ACT-REISSUE-COUPON", "valid_days": 7, "cap_fen": 10000},
    },

    # --- 02_赔付制度/特殊情况与免责制度（高优先级例外）---
    "COMP-EX-003": {
        "priority": 5,
        "condition": {
            "intent": "取餐柜异常",
            "safety_hazard": True,
            "match": {"field": "ev_blob", "contains_any": ["冒烟", "安全告警", "漏电", "焦糊"]},
            "hit_reason": "R1精确命中: 检测到紧急安全告警事件",
        },
        "action": {"primary": "ACT-ESCALATE-SAFETY", "cap_fen": 0},
    },
    "COMP-EX-002": {
        "priority": 10,
        "condition": {
            "intent": "超时催送",
            "city": "深圳",
            "force_majeure_code": "WX-RAIN-ORANGE",
            "match": {"field": "order.force_majeure_code", "eq": "WX-RAIN-ORANGE"},
            "hit_reason": "R1精确命中: city={order.city} AND force_majeure={order.force_majeure_code}",
        },
        "action": {"primary": "ACT-COUPON-NO-THRESHOLD", "fixed_coupon_fen": 1000, "cap_fen": 1000},
    },
    "COMP-EX-001": {
        "priority": 15,
        "condition": {
            "force_majeure": True,
            "exclude_codes": ["WX-RAIN-ORANGE"],
            "match": {
                "all": [
                    {"field": "order.force_majeure_code", "not_null": True},
                    {"field": "order.force_majeure_code", "not_in": ["WX-RAIN-ORANGE"]},
                ]
            },
            "hit_reason": "R1精确命中: 不可抗力编码={order.force_majeure_code}",
        },
        "action": {"cancel_action": "ACT-FULL-REFUND", "delay_action": "ACT-NO-COMP-EXPLAIN", "cap_fen": 20000},
    },
    "COMP-EX-004": {
        "priority": 20,
        "condition": {
            "requires_human_review": True,
            "match": {
                "any": [
                    {"field": "gaps_count", "gt": 0},
                    {"field": "ev_blob", "contains_any": ["跨单对比", "平稳着陆", "格口异常开启"]},
                ]
            },
            "hit_reason": "R1精确命中: 存在关键取证字段缺失或需人工核责/酌情复核事件",
        },
        "action": {"primary": "ACT-TRANSFER-HUMAN", "cap_fen": 0},
    },

    # --- 02_赔付制度/超时赔付制度 ---
    "COMP-TIMEOUT-001": {
        "priority": 30,
        "condition": {
            "intent": "超时催送",
            "late_minutes_min": 10,
            "force_majeure": False,
            "match": {
                "all": [
                    {"field": "order.late_minutes", "gte": 10},
                    {"field": "order.force_majeure_code", "is_null": True},
                ]
            },
            "hit_reason": "R1精确命中: late_minutes={order.late_minutes}>=10 AND 非不可抗力",
        },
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
        "condition": {
            "intent": "超时催送",
            "late_minutes_max_exclusive": 10,
            "push_delay_minutes_gt": 15,
            "match": {
                "all": [
                    {"field": "order.late_minutes", "lt": 10},
                    {"field": "order.force_majeure_code", "is_null": True},
                ]
            },
            "hit_reason": "R1精确命中: late_minutes={order.late_minutes}<10（未达起赔门槛或仅推送延迟）",
        },
        "action": {"primary": "ACT-NO-COMP-EXPLAIN", "push_delay_coupon_fen": 500, "cap_fen": 500},
    },
    "COMP-TIMEOUT-003": {
        "priority": 35,
        "condition": {
            "intent": "赔付与费用争议",
            "sub_type": "timeout_recalc_diff",
            "prior_compensated": True,
            "match": {
                "all": [
                    {"field": "order.prior_compensated_fen", "gt": 0},
                    {"field": "order.late_minutes", "gte": 10},
                ]
            },
            "hit_reason": "R1精确命中: 历史已赔{order.prior_compensated_fen}分且实际超时{order.late_minutes}分钟",
        },
        "action": {"primary": "ACT-COUPON-NO-THRESHOLD", "formula": "target_timeout_payout - prior_compensated_fen", "cap_fen": 20000},
    },

    # --- 02_赔付制度/餐损与未送达赔付制度 ---
    "COMP-SPILL-001": {
        "priority": 35,
        "condition": {
            "intent": "餐品洒漏",
            "severity": "mild",
            "spill_ratio_lt": 0.30,
            "match": {"field": "ev_blob", "contains_any": ["轻度"]},
            "hit_reason": "R1精确命中: 降落轻度渗漏（不足30%且可食用）",
        },
        "action": {"primary": "ACT-PARTIAL-REFUND", "ratio": 0.30, "round_to_fen": 100, "cap_fen": 20000},
    },
    "COMP-SPILL-002": {
        "priority": 30,
        "condition": {
            "intent": "餐品洒漏",
            "severity": "severe",
            "spill_ratio_gte": 0.30,
            "match": {"field": "ev_blob", "contains_any": ["降落冲击", "严重", "洒漏达30%", "泼洒约一半"]},
            "hit_reason": "R1精确命中: 降落冲击导致严重洒漏无法食用",
        },
        "action": {"primary": "ACT-FULL-REFUND", "ratio": 1.00, "cap_fen": 20000},
    },
    "COMP-SPILL-003": {
        "priority": 32,
        "condition": {
            "intent": "餐品洒漏",
            "sub_type": "partial_item_or_packaging_dispute",
            "match": {"field": "ev_blob", "contains_any": ["单份", "小菜", "平稳着陆"]},
            "hit_reason": "R1精确命中: 局部单份损坏/缺件或外包装完好归责争议",
        },
        "action": {"primary": "ACT-PARTIAL-REFUND", "ratio": 0.50, "round_to_fen": 100, "dispute_action": "ACT-TRANSFER-HUMAN", "cap_fen": 20000},
    },
    "COMP-UNDELIV-001": {
        "priority": 30,
        "condition": {
            "intent": "未收到餐",
            "slot_empty_or_not_delivered": True,
            "match": {"field": "ev_blob", "contains_any": ["未入柜", "未实际入柜", "空投异常"]},
            "hit_reason": "R1精确命中: 传感器确认格口为空/未实际入柜",
        },
        "action": {"primary": "ACT-FULL-REFUND", "secondary": ["ACT-COUPON-NO-THRESHOLD"], "coupon_fen": 500, "cap_fen": 20000},
    },
    "COMP-UNDELIV-002": {
        "priority": 30,
        "condition": {
            "intent": "未收到餐",
            "wrong_order_placed": True,
            "match": {"field": "ev_blob", "contains_any": ["错放", "贴码错误"]},
            "hit_reason": "R1精确命中: 地勤装机贴码错放他单餐品",
        },
        "action": {"primary": "ACT-FULL-REFUND", "cap_fen": 20000},
    },
    "COMP-UNDELIV-003": {
        "priority": 35,
        "condition": {
            "intent": "未收到餐",
            "picked_up_by_tail_or_cleared_over_60m": True,
            "match": {"field": "ev_blob", "contains_any": ["尾号开柜", "超期清柜", "异常开启"]},
            "hit_reason": "R1精确命中: 柜机记录已验尾号取餐/超期清柜/异常开门",
        },
        "action": {"primary": "ACT-NO-COMP-EXPLAIN", "dispute_video_action": "ACT-TRANSFER-HUMAN", "cap_fen": 0},
    },
    "COMP-CABINET-001": {
        "priority": 35,
        "condition": {
            "intent": "取餐柜异常",
            "remote_unlock_available": True,
            "match": {
                "all": [
                    {"field": "ev_blob", "contains_any": ["支持后台远程开锁", "后台在线可远程开锁", "后台在线"]},
                    {"field": "ev_blob", "not_contains_any": ["失败"]},
                ]
            },
            "hit_reason": "R1精确命中: 柜机轻微异常且后台在线支持远程协助",
        },
        "action": {"primary": "ACT-REMOTE-UNLOCK", "alt_action": "ACT-RESCHEDULE", "secondary": ["ACT-COUPON-NO-THRESHOLD"], "coupon_fen": 1000, "cap_fen": 1000},
    },
    "COMP-CABINET-002": {
        "priority": 30,
        "condition": {
            "intent": "取餐柜异常",
            "cabinet_offline_or_unlock_failed": True,
            "match": {"field": "ev_blob", "contains_any": ["柜机断电", "柜机宕机", "锁控卡死", "远程开锁失败", "黑屏断电"]},
            "hit_reason": "R1精确命中: 起降柜严重故障且无法远程开柜取餐",
        },
        "action": {"primary": "ACT-FULL-REFUND", "secondary": ["ACT-COUPON-NO-THRESHOLD"], "coupon_fen": 1000, "cap_fen": 20000},
    },
}

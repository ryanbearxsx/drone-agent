"""
全链路核心数据结构（契约定义，对应飞书技术方案 9.1 节）。

所有模块（入口校验 / 三层取证 / 四路召回 / 大模型裁定 / 引用硬校验 / 坐席确认与回流）
全部通过本文件的 Pydantic 模型传递数据，保证字段类型、枚举范围和金额上限 100% 受控。
"""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

# 美团标准 16 位纯数字订单号正则
MEITUAN_ORDER_ID_RE = re.compile(r"^\d{16}$")

# 8 类一级意图 + 入口拦截标记
IntentType = Literal[
    "超时催送",
    "取消与退款",
    "未收到餐",
    "餐品洒漏",
    "取餐柜异常",
    "赔付与费用争议",
    "重复投诉与催办",
    "其他 / 无法归类",
    "入口拦截",
]

# 责任方统一枚举
LiabilityType = Literal[
    "平台/运力责任",
    "商家责任",
    "顾客责任",
    "不可抗力（免责）",
    "无责（正常履约）",
    "待人工核实",
    "无（范围外/入口拦截）",
]

# 流程最终去向（对齐 PM 异常出口）
StageOutcomeType = Literal[
    "ADJUDICATED",      # 正常产出带引用的结构化裁定建议
    "TRANSFER_HUMAN",   # 合法转人工（信息不足/范围外/安全险情/无适用规则/校验重试失败）
    "REJECT_AT_ENTRY",  # 第 ① 步入口拦截退出（空单号/非16位/查无此单/非无人机单）
]

# 5 类分歧归因（对齐飞书 5.3 / 9.9，每条分歧归到唯一上游模块）
DivergenceCategory = Literal[
    "意图错",
    "事实错",
    "规则错",
    "检索错",
    "表达错",
]


# ==============================================================================
# 契约一：B-① 座舱坐席进线输入（右侧副驾侧边栏打包提交）
# ==============================================================================

class CustomerTurn(BaseModel):
    """顾客在左侧聊天窗发送的单条消息（支持多轮连发；图片暂以文字占位描述）。"""
    seq: int = Field(..., ge=1, description="消息顺序号，从 1 开始")
    ts: str = Field(..., description="消息时间，如 18:50:02")
    text: str = Field(..., min_length=1, description="顾客原话或图片文字描述")


class ChannelMeta(BaseModel):
    """会话上下文元数据。"""
    city: Literal["深圳", "上海"] = Field(..., description="服务城市")
    channel: Literal["IM", "PHONE"] = Field(default="IM", description="进线渠道")
    ticket_id: str = Field(default="", description="当前客服工单号")


class CockpitRequest(BaseModel):
    """
    座舱右侧副驾传给 Agent 的标准输入包（分区结构，防止信任污染）：
    - order_id：左栏自动绑定的 16 位美团订单号（可信主键，仍须第 ① 步强校验）
    - customer_turns：顾客连发的一条或多条原话（不可信声明，冲突时以系统事实为准）
    - agent_note：坐席手动填写的补充观察（辅助上下文，不可覆盖系统事实）
    """
    order_id: str = Field(default="", description="16 位纯数字美团订单号（允许传空或错号用于测入口拦截）")
    customer_turns: list[CustomerTurn] = Field(..., min_length=1, description="顾客多轮消息列表")
    agent_note: str = Field(default="", description="坐席补充说明（可选）")
    meta: ChannelMeta

    def is_valid_order_id_format(self) -> bool:
        """检查是否符合美团 16 位纯数字订单号格式。"""
        return bool(MEITUAN_ORDER_ID_RE.match(self.order_id.strip()))


class EvalQueryRecord(CockpitRequest):
    """评测集专用输入记录（在标准座舱输入外附加评测标签，用于 105 题自动跑分）。"""
    case_id: str
    intent: IntentType
    secondary_intents: list[IntentType] = Field(default_factory=list)
    input_mode: Literal["single_turn", "multi_turn", "with_agent_note", "entry_invalid"]
    case_type: Literal["正常", "冲突", "多诉求", "信号不足", "入口拦截"]


# ==============================================================================
# 契约二：B-③ 三层事实取证快照（5 系统并行 + 条件追加）
# ==============================================================================

class EntryCheckResult(BaseModel):
    """第 ① 步订单准入校验结果（美团无人机与普通外卖共用 16 位单号，必须查 delivery_type）。"""
    order_exists: bool
    is_drone_order: bool
    delivery_type: Optional[Literal["DRONE", "GROUND_RIDER", "SELF_PICKUP"]] = None
    reject_reason: Optional[str] = None


class OrderFact(BaseModel):
    """聚合后的订单与履约核心事实（金额统一用分，时间统一用 ISO 8601）。"""
    order_id: str
    city: Literal["深圳", "上海"]
    route_id: str
    cabinet_id: str
    category_id: str
    status: str
    paid_amount_fen: int = Field(..., ge=0)
    delivery_fee_fen: int = Field(..., ge=0)
    coupon_amount_fen: int = Field(default=0, ge=0)
    order_time: str
    promise_time: str
    actual_delivered_time: Optional[str] = None
    query_time: str
    late_minutes: int = Field(default=0, ge=0)
    pickup_time: Optional[str] = None
    cancel_reason: Optional[str] = None
    force_majeure_code: Optional[str] = None
    prior_compensated_fen: int = Field(default=0, ge=0)
    prior_ticket_id: Optional[str] = None


class TimelineEvent(BaseModel):
    """按时间排列的单条履约/飞行/柜机/工单/气象事件（供裁定引用与前端溯源）。"""
    id: str = Field(..., description="事件唯一编号，如 EV-Q001-01")
    ts: str = Field(..., description="事件发生时刻，如 11:42:00")
    type: str = Field(..., description="事件类型，如 延迟起飞 / 盘旋等待 / 暴雨预警")
    source: Literal["order", "fulfillment", "flight", "cabinet", "ticket", "weather_airspace"]
    detail: str


class FactGap(BaseModel):
    """取证缺失项（补不齐绝不瞎猜，显式标注给裁定和前端）。"""
    field: str
    reason: str


class FactConflict(BaseModel):
    """系统事实与顾客口述（或多系统间）的冲突记录（冲突不自动掩盖，全部保留高亮）。"""
    field: str
    customer_claim: str
    system_fact: str


class FactSnapshot(BaseModel):
    """第 ③ 步最终产出的不可变事实快照（确保后续系统状态变化不影响本单复现）。"""
    case_id: str
    snapshot_id: str
    entry_check: EntryCheckResult
    order: Optional[OrderFact] = None
    events: list[TimelineEvent] = Field(default_factory=list)
    gaps: list[FactGap] = Field(default_factory=list)
    conflicts: list[FactConflict] = Field(default_factory=list)


# ==============================================================================
# 契约三：B-④ 四路召回与重排组装产出（送第 ⑤ 步裁定与第 ⑥ 步校验）
# ==============================================================================

class RetrievedMaterial(BaseModel):
    """召回组装后的单条知识材料。"""
    chunk_id: str
    rule_id: Optional[str] = None
    content_type: Literal["rule", "sop", "faq", "script", "case"]
    authority: Literal["A", "B", "C"]
    doc_version: str
    citable: bool = Field(..., description="仅 A 级正式规则为 true，第 ⑥ 步只校验 citable=true 的 rule_id")
    source_channel: Literal["R1_RULE_MATCH", "R2_BM25_RULE", "R3_VEC_AUX", "R4_VEC_CASE", "MUST_INCLUDE"]
    rerank_score: float = Field(..., ge=0.0, le=1.0)
    hit_reason: str
    content: str


class RetrievalResult(BaseModel):
    """第 ④ 步召回层完整返回结构（含内部子阶段耗时埋点）。"""
    kb_version: str
    retrieval_rounds: int = Field(default=1, ge=1, le=3)
    degraded: bool = Field(default=False, description="是否因超过 1.2s/300ms 触发超时降级")
    has_applicable_rule: bool
    materials: list[RetrievedMaterial] = Field(default_factory=list)
    stage_timings_ms: dict[str, float] = Field(
        default_factory=dict,
        description="检索内部子阶段耗时与缓存/下推标记（snapshot_cache_ms/r1_ms/r2_bm25_ms/embed_ms/r3_r4_vec_ms/rerank_ms/total_ms）",
    )


# ==============================================================================
# 契约四：B-⑤ 裁定输出、B-⑧ 坐席确认、B-⑨ 幂等执行回执与 C 分歧台账
# ==============================================================================

class AdjudicationResult(BaseModel):
    """
    大模型产出的结构化裁定建议（同时也是 105 条金标准答案的数据结构）。
    内置 3 条硬防线，任何越界数据在解析阶段直接拦截：
    1. refund_amount_fen + coupon_amount_fen 必须严格等于 compensation_amount_fen；
    2. 单项赔付不得超过 20000 分（200 元硬上限）；
    3. TRANSFER_HUMAN / REJECT_AT_ENTRY 严禁输出非 0 赔付金额。
    """
    case_id: str = Field(default="")
    order_id: str = Field(default="")
    stage_outcome: StageOutcomeType
    intent: IntentType
    secondary_intents: list[IntentType] = Field(default_factory=list)
    fact_conflict_detected: bool = False
    conflict_summary: str = ""
    liability: LiabilityType
    decision_summary: str = Field(..., min_length=1)
    recommended_action: str = Field(..., description="主动作编码，必须在 action_whitelist.csv 中")
    secondary_actions: list[str] = Field(default_factory=list)
    refund_amount_fen: int = Field(default=0, ge=0, le=20000)
    coupon_amount_fen: int = Field(default=0, ge=0, le=20000)
    compensation_amount_fen: int = Field(default=0, ge=0)
    cited_rule_ids: list[str] = Field(default_factory=list)
    cited_sop_ids: list[str] = Field(default_factory=list)
    cited_event_ids: list[str] = Field(default_factory=list)
    needs_human: bool = False
    human_reason: str = ""

    @model_validator(mode="after")
    def validate_financial_and_outcome_rules(self) -> "AdjudicationResult":
        if self.refund_amount_fen + self.coupon_amount_fen != self.compensation_amount_fen:
            raise ValueError(
                f"金额拆分不一致: refund({self.refund_amount_fen}) + coupon({self.coupon_amount_fen}) "
                f"!= compensation({self.compensation_amount_fen})"
            )
        if self.stage_outcome in ("TRANSFER_HUMAN", "REJECT_AT_ENTRY"):
            if self.compensation_amount_fen != 0:
                raise ValueError(
                    f"当 stage_outcome={self.stage_outcome} 时，赔付金额必须为 0，"
                    f"当前为 {self.compensation_amount_fen}"
                )
        if self.stage_outcome == "TRANSFER_HUMAN" and not self.needs_human:
            raise ValueError("当 stage_outcome=TRANSFER_HUMAN 时，needs_human 必须为 True")
        return self


class SeatConfirmRequest(BaseModel):
    """第 ⑧ 步坐席确认动作：采纳 / 修改（必填理由）/ 否决（必填理由）。"""
    case_id: str
    order_id: str
    seat_id: str = Field(default="SEAT-001", description="当前操作坐席工号")
    decision: Literal["ACCEPT", "MODIFY", "REJECT"]
    reason: str = Field(default="", description="修改或否决时必填理由（保证 100% 留痕）")
    modified_action: Optional[str] = None
    modified_refund_fen: Optional[int] = Field(default=None, ge=0, le=20000)
    modified_coupon_fen: Optional[int] = Field(default=None, ge=0, le=20000)
    adjudication_version: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_reason_required(self) -> "SeatConfirmRequest":
        if self.decision in ("MODIFY", "REJECT") and not self.reason.strip():
            raise ValueError("坐席选择「修改」或「否决」时，必须填写理由，不允许空白提交")
        return self


class ExecutionReceipt(BaseModel):
    """第 ⑨ 步动作执行回执（含幂等键，防止坐席重复点击导致重复发券/退款）。"""
    idempotency_key: str = Field(..., description="幂等键：case_id:action:version")
    case_id: str
    order_id: str
    seat_id: str
    action_code: str
    refund_amount_fen: int = Field(default=0, ge=0, le=20000)
    coupon_amount_fen: int = Field(default=0, ge=0, le=20000)
    dry_run: bool = Field(default=True, description="Demo 期走 dry-run 模拟回执")
    accepted: bool
    duplicate_blocked: bool = Field(default=False, description="是否命中幂等键拦截了重复提交")
    message: str


class DivergenceRecord(BaseModel):
    """阶段 C 反馈回流：分歧台账固定结构（5 类归因，每条分歧定位到唯一模块）。"""
    case_id: str
    order_id: str
    expected_summary: str
    actual_summary: str
    divergence_type: DivergenceCategory
    owner_module: Literal[
        "意图识别模块",
        "事实取证模块",
        "知识库（规则库）模块",
        "召回与重排模块",
        "裁定与 Prompt 模块",
    ]
    recorder: str
    status: Literal[
        "待处理",
        "已修意图",
        "已修取证",
        "已修规则",
        "已修检索",
        "已修Prompt",
        "已确认不影响",
    ] = "待处理"

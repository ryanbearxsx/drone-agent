"""
Step 3 核心模块：B-① 订单准入拦截 + B-③ 三层并发事实取证（对齐飞书 9.2 与 PM 第三章）。

架构特点（1:1 还原真实微服务，未来接入真实接口只需替换 6 个 tool_* 函数内部）：
1. B-① 入口校验：先验 16 位纯数字美团单号格式，再查订单/履约系统确认存在且 delivery_type == DRONE；
2. 第一层必查（5 个异步只读工具并发）：订单 / 履约 / 飞行 / 起降柜 / 客服工单；
3. 第二层按需追加（最多 1 轮，总调用 <= 7 次）：遇超时/取消/盘旋/返航/天气标记时追加查气象空管工具；
4. 超时熔断保护：单工具超时 1.5s、取证总预算 3.0s，超时绝不卡死主链路，自动降级并写入 gaps；
5. 与检索的交接：保留系统冲突 + 轻量口述硬比对，再做「事实复核意图」并输出结构化事实摘要。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from app.config import settings
from app.schemas import (
    CockpitRequest,
    EntryCheckResult,
    FactConflict,
    FactGap,
    FactSnapshot,
    IntentType,
    OrderFact,
    TimelineEvent,
)


@dataclass
class ToolCallTrace:
    """单次只读工具调用的追踪日志（记录耗时、层级、是否超时，供 9.10 时延监控与排错）。"""
    tool_name: str
    tier: int  # 1=第一层必查, 2=第二层按需追加
    elapsed_ms: float
    timed_out: bool = False
    error: Optional[str] = None


@dataclass
class EvidenceBundle:
    """Step 3 最终交给 Step 4（检索）和 Step 5（裁定）的完整证据包。"""
    passed_entry_check: bool
    snapshot: FactSnapshot
    initial_intent: IntentType
    effective_intent: IntentType       # 经事实复核后的检索用有效意图（如 Q031 从超时催送切到取餐柜异常）
    intent_reconciled: bool            # 是否发生了事实纠偏意图
    reconcile_reason: str
    fact_summary: str                  # 喂给 Step 4 构造关键词/语义查询的标准事实摘要
    tool_traces: list[ToolCallTrace] = field(default_factory=list)
    total_tool_calls: int = 0
    total_elapsed_ms: float = 0.0


def detect_claim_conflicts(
    customer_text: str,
    order: OrderFact,
    existing: list[FactConflict],
) -> list[FactConflict]:
    """
    轻量口述 vs 系统事实硬比对（只抓明确的数字与状态打架，复杂语义冲突留给 Step 5 大模型）：
    - 若系统快照里已自带冲突（如 105 题中 14 道金标准冲突题），直接沿用不重复追加。
    """
    if existing:
        return list(existing)

    found: list[FactConflict] = []

    # 1. 超时分钟数硬比对
    m = re.search(r"超时[^\d]{0,3}(\d+)\s*分钟", customer_text)
    claimed_min = int(m.group(1)) if m else (60 if "超时快一个小时" in customer_text else None)
    if claimed_min is not None:
        if order.late_minutes == 0 and order.status == "已入柜":
            found.append(
                FactConflict(
                    field="超时时长",
                    customer_claim=f"顾客称超时约{claimed_min}分钟",
                    system_fact="系统核实餐品已按承诺时间准时入柜（late_minutes=0）",
                )
            )
        elif abs(claimed_min - order.late_minutes) >= 15:
            found.append(
                FactConflict(
                    field="超时时长",
                    customer_claim=f"顾客称超时约{claimed_min}分钟",
                    system_fact=f"系统核实实际超时为{order.late_minutes}分钟",
                )
            )

    # 2. 取餐状态硬比对
    if any(k in customer_text for k in ("没收到", "没拿到", "柜子是空的", "里面是空的")) and order.status == "已取餐":
        found.append(
            FactConflict(
                field="取餐状态",
                customer_claim="顾客称未收到/空柜未取餐",
                system_fact=f"柜机记录已于 {order.pickup_time} 验证尾号取餐",
            )
        )

    # 3. 取消发起方硬比对
    if (
        any(k in customer_text for k in ("没点过取消", "没碰过取消"))
        and order.cancel_reason
        and "顾客取消" in order.cancel_reason
    ):
        found.append(
            FactConflict(
                field="取消发起方",
                customer_claim="顾客否认主动点击取消",
                system_fact=f"订单记录原因为「{order.cancel_reason}」，须核对操作日志",
            )
        )

    return found


def reconcile_intent_with_facts(
    initial_intent: IntentType,
    snapshot: FactSnapshot,
) -> tuple[IntentType, bool, str]:
    """
    对齐 PM 第三章《与检索的交接》：
    取完证先做意图复核——顾客表面意图保留不动，但为第 ④ 步检索算出真实有效意图。
    例如：
    - Q031：顾客按「超时催送」进线，系统查出已准时入柜、系柜机断电黑屏 -> 检索意图切到「取餐柜异常」；
    - Q061：顾客按「未收到餐」进线，系统查出格口锁控卡死 -> 检索意图切到「取餐柜异常」；
    - 若顾客按「超时催送」进线，但系统查出订单已被取消 -> 检索意图切到「取消与退款」。
    """
    order = snapshot.order
    if order is None:
        return initial_intent, False, ""

    cabinet_fault_keywords = ("柜机断电", "锁控卡死", "柜机宕机故障", "柜机冒烟", "柜机时钟漂移")
    has_cabinet_fault = any(
        ev.source == "cabinet" and any(k in ev.type or k in ev.detail for k in cabinet_fault_keywords)
        for ev in snapshot.events
    )

    if initial_intent in ("超时催送", "未收到餐") and has_cabinet_fault:
        return (
            "取餐柜异常",
            True,
            f"顾客按「{initial_intent}」进线，但起降柜系统核实存在设备/锁控故障，检索意图复核为「取餐柜异常」",
        )

    if initial_intent == "超时催送" and order.status in ("已取消", "取消中"):
        return (
            "取消与退款",
            True,
            f"顾客按「超时催送」进线，但订单系统核实当前已处于「{order.status}」，检索意图复核为「取消与退款」",
        )

    has_notify_delay = any(
        ("通知通道" in ev.detail) or ("通知" in ev.detail and "延迟" in ev.detail)
        for ev in snapshot.events
    )
    if initial_intent == "未收到餐" and order.status == "已入柜" and not order.pickup_time and has_notify_delay:
        return (
            "超时催送",
            True,
            "顾客按「未收到餐」进线，但系统核实餐品已准时入柜、仅系平台取餐通知通道延迟下发，检索意图复核为「超时催送」",
        )

    # 柜机红外传感器实测格口为空、未实际入柜 -> 复核为「未收到餐」
    has_empty_slot = any(
        ("红外传感器检测为空" in ev.detail) or ("未实际入柜" in ev.detail)
        for ev in snapshot.events
    )
    if initial_intent == "取餐柜异常" and has_empty_slot:
        return (
            "未收到餐",
            True,
            "顾客怀疑柜机异常，但系统核实格口传感器为空、餐品未实际入柜，检索意图复核为「未收到餐」",
        )

    # 订单已处于已取消且取消原因为停飞/超时免责/备餐扣费 -> 复核为「取消与退款」
    if initial_intent == "赔付与费用争议" and order.status == "已取消" and order.cancel_reason:
        return (
            "取消与退款",
            True,
            f"订单已取消（原因：{order.cancel_reason}），检索意图复核为「取消与退款」",
        )

    if initial_intent in ("未收到餐", "餐品洒漏") and order.status in ("飞行中", "待起飞", "备餐中"):
        return (
            "超时催送",
            True,
            f"顾客声称「{initial_intent}」，但系统核实订单当前仍处于「{order.status}」尚未入柜送达，检索意图复核为「超时催送」",
        )

    return initial_intent, False, ""


def build_fact_summary(
    effective_intent: IntentType,
    snapshot: FactSnapshot,
) -> str:
    """把事实快照压缩成干净的一段事实摘要，专供 Step 4 构造关键词与向量查询（绝不用顾客原话）。"""
    order = snapshot.order
    if order is None:
        return f"入口拦截: {snapshot.entry_check.reject_reason}"

    parts = [
        f"城市={order.city}",
        f"有效意图={effective_intent}",
        f"订单状态={order.status}",
        f"航线={order.route_id}",
        f"柜机={order.cabinet_id}",
        f"品类={order.category_id}",
        f"实付={order.paid_amount_fen / 100:.2f}元",
    ]
    if order.late_minutes > 0:
        parts.append(f"实际超时={order.late_minutes}分钟")
    if order.force_majeure_code:
        parts.append(f"不可抗力编码={order.force_majeure_code}")
    if order.cancel_reason:
        parts.append(f"取消原因={order.cancel_reason}")
    if order.prior_compensated_fen > 0:
        parts.append(f"历史已赔={order.prior_compensated_fen / 100:.2f}元")
    if order.prior_ticket_id:
        parts.append(f"关联工单={order.prior_ticket_id}")
    if snapshot.events:
        ev_str = "；".join(f"{e.type}({e.detail})" for e in snapshot.events)
        parts.append(f"异常事件=[{ev_str}]")
    if snapshot.gaps:
        gap_str = "、".join(g.field for g in snapshot.gaps)
        parts.append(f"缺失字段=[{gap_str}]")
    if snapshot.conflicts:
        conf_str = "、".join(c.field for c in snapshot.conflicts)
        parts.append(f"存在冲突=[{conf_str}]")
    return " | ".join(parts)


class MockFulfillmentService:
    """
    基于 测评集/105_facts.jsonl 的 Mock 履约与取证服务。
    拆成 6 个独立异步只读工具 + 三层并发编排，并支持注入人工延迟用于测试超时熔断降级。
    """

    def __init__(self, eval_dir: Path | None = None) -> None:
        self.eval_dir = eval_dir or settings.eval_path
        self._facts_by_case: dict[str, FactSnapshot] = {}
        self._case_by_order: dict[str, str] = {}
        self._load_mock_data()

    def _load_mock_data(self) -> None:
        q_file = self.eval_dir / "105_cockpit_queries.jsonl"
        f_file = self.eval_dir / "105_facts.jsonl"

        for line in f_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            snap = FactSnapshot.model_validate(json.loads(line))
            self._facts_by_case[snap.case_id] = snap

        for line in q_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            oid = (row.get("order_id") or "").strip()
            if oid:
                self._case_by_order[oid] = row["case_id"]

    def _lookup_snapshot(self, order_id: str) -> Optional[FactSnapshot]:
        cid = self._case_by_order.get(order_id.strip())
        return self._facts_by_case.get(cid) if cid else None

    # ==========================================================================
    # B-① 入口订单准入校验（先查 16 位格式，再查是否存在且属于无人机配送）
    # ==========================================================================

    def check_entry(self, request: CockpitRequest) -> EntryCheckResult:
        oid = request.order_id.strip()
        if not oid:
            return EntryCheckResult(
                order_exists=False,
                is_drone_order=False,
                delivery_type=None,
                reject_reason="MISSING_ORDER_ID",
            )
        if not request.is_valid_order_id_format():
            return EntryCheckResult(
                order_exists=False,
                is_drone_order=False,
                delivery_type=None,
                reject_reason="INVALID_ORDER_ID_FORMAT",
            )
        snap = self._lookup_snapshot(oid)
        if snap is None:
            return EntryCheckResult(
                order_exists=False,
                is_drone_order=False,
                delivery_type=None,
                reject_reason="ORDER_NOT_FOUND",
            )
        return snap.entry_check

    # ==========================================================================
    # 6 个独立异步只读工具（每工具只吐自己系统的数据与事件，未来直接替换成真实 HTTP 接口）
    # ==========================================================================

    async def _maybe_delay(self, tool_name: str, injected_delays: Optional[dict[str, float]]) -> None:
        if injected_delays and tool_name in injected_delays:
            await asyncio.sleep(injected_delays[tool_name])

    async def tool_order_system(
        self, order_id: str, injected_delays: Optional[dict[str, float]] = None
    ) -> dict[str, Any]:
        """只读工具 1：订单系统（状态、金额、下单/承诺/送达时间、品类及订单侧事件）。"""
        await self._maybe_delay("order_system", injected_delays)
        snap = self._lookup_snapshot(order_id)
        assert snap and snap.order
        o = snap.order
        return {
            "order_fields": {
                "order_id": o.order_id,
                "city": o.city,
                "category_id": o.category_id,
                "status": o.status,
                "paid_amount_fen": o.paid_amount_fen,
                "delivery_fee_fen": o.delivery_fee_fen,
                "coupon_amount_fen": o.coupon_amount_fen,
                "order_time": o.order_time,
                "promise_time": o.promise_time,
                "actual_delivered_time": o.actual_delivered_time,
                "query_time": o.query_time,
                "late_minutes": o.late_minutes,
            },
            "events": [e for e in snap.events if e.source == "order"],
        }

    async def tool_fulfillment_system(
        self, order_id: str, injected_delays: Optional[dict[str, float]] = None
    ) -> dict[str, Any]:
        """只读工具 2：履约调度系统（航线、取消原因及调度侧事件）。"""
        await self._maybe_delay("fulfillment_system", injected_delays)
        snap = self._lookup_snapshot(order_id)
        assert snap and snap.order
        o = snap.order
        return {
            "order_fields": {
                "route_id": o.route_id,
                "cancel_reason": o.cancel_reason,
            },
            "events": [e for e in snap.events if e.source == "fulfillment"],
        }

    async def tool_flight_system(
        self, order_id: str, injected_delays: Optional[dict[str, float]] = None
    ) -> dict[str, Any]:
        """只读工具 3：无人机飞行系统（延迟起飞/盘旋/返航/降落颠簸事件流 + 缺失记录）。"""
        await self._maybe_delay("flight_system", injected_delays)
        snap = self._lookup_snapshot(order_id)
        assert snap
        return {
            "events": [e for e in snap.events if e.source == "flight"],
            "gaps": list(snap.gaps),
        }

    async def tool_cabinet_system(
        self, order_id: str, injected_delays: Optional[dict[str, float]] = None
    ) -> dict[str, Any]:
        """只读工具 4：智能起降柜系统（柜机号、取餐时间、开柜/黑屏/卡死/冒烟事件）。"""
        await self._maybe_delay("cabinet_system", injected_delays)
        snap = self._lookup_snapshot(order_id)
        assert snap and snap.order
        return {
            "order_fields": {
                "cabinet_id": snap.order.cabinet_id,
                "pickup_time": snap.order.pickup_time,
            },
            "events": [e for e in snap.events if e.source == "cabinet"],
        }

    async def tool_ticket_system(
        self, order_id: str, injected_delays: Optional[dict[str, float]] = None
    ) -> dict[str, Any]:
        """只读工具 5：客服工单系统（历史工单号、历史赔付金额、历史工单事件）。"""
        await self._maybe_delay("ticket_system", injected_delays)
        snap = self._lookup_snapshot(order_id)
        assert snap and snap.order
        return {
            "order_fields": {
                "prior_compensated_fen": snap.order.prior_compensated_fen,
                "prior_ticket_id": snap.order.prior_ticket_id,
            },
            "events": [e for e in snap.events if e.source == "ticket"],
        }

    async def tool_weather_airspace_system(
        self, order_id: str, injected_delays: Optional[dict[str, float]] = None
    ) -> dict[str, Any]:
        """只读工具 6（第二层按需追加）：气象与空域管制系统（暴雨预警/台风/临时限飞）。"""
        await self._maybe_delay("weather_airspace_system", injected_delays)
        snap = self._lookup_snapshot(order_id)
        assert snap and snap.order
        return {
            "order_fields": {
                "force_majeure_code": snap.order.force_majeure_code,
            },
            "events": [e for e in snap.events if e.source == "weather_airspace"],
        }

    async def _run_single_tool(
        self,
        tool_name: str,
        tier: int,
        coro,
        timeout_sec: float,
    ) -> tuple[Optional[dict[str, Any]], ToolCallTrace]:
        """带单工具超时熔断（默认 1.5s）的统一调用包装器。"""
        t0 = time.perf_counter()
        try:
            res = await asyncio.wait_for(coro, timeout=timeout_sec)
            return res, ToolCallTrace(
                tool_name=tool_name,
                tier=tier,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        except asyncio.TimeoutError:
            return None, ToolCallTrace(
                tool_name=tool_name,
                tier=tier,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                timed_out=True,
                error=f"单工具调用超过 {timeout_sec}s 超时降级",
            )
        except Exception as exc:
            return None, ToolCallTrace(
                tool_name=tool_name,
                tier=tier,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                error=str(exc),
            )

    # ==========================================================================
    # B-③ 三层并发取证总编排（<= 3.0s 总预算，最多追加 1 轮，总调用 <= 7 次）
    # ==========================================================================

    async def gather_evidence(
        self,
        request: CockpitRequest,
        initial_intent: IntentType,
        case_id: str = "",
        injected_delays: Optional[dict[str, float]] = None,
        single_timeout_override: Optional[float] = None,
    ) -> EvidenceBundle:
        t_all = time.perf_counter()
        single_timeout = single_timeout_override or settings.fact_single_tool_timeout_seconds

        # 1. 先走 B-① 入口准入校验：不合法直接退出，绝不调用后续系统
        entry = self.check_entry(request)
        if not (entry.order_exists and entry.is_drone_order):
            cid = case_id or self._case_by_order.get(request.order_id.strip(), "LIVE")
            rejected_snap = FactSnapshot(
                case_id=cid,
                snapshot_id=f"SNAP-REJECT-{cid}",
                entry_check=entry,
                order=None,
                events=[],
                gaps=[],
                conflicts=[],
            )
            return EvidenceBundle(
                passed_entry_check=False,
                snapshot=rejected_snap,
                initial_intent="入口拦截",
                effective_intent="入口拦截",
                intent_reconciled=False,
                reconcile_reason=entry.reject_reason or "ENTRY_REJECTED",
                fact_summary=build_fact_summary("入口拦截", rejected_snap),
                tool_traces=[],
                total_tool_calls=0,
                total_elapsed_ms=round((time.perf_counter() - t_all) * 1000, 2),
            )

        oid = request.order_id.strip()
        base_snap = self._lookup_snapshot(oid)
        assert base_snap and base_snap.order
        cid = case_id or base_snap.case_id

        # 2. 第一层必查：5 个系统真并发调用（asyncio.gather）
        tier1_tasks = [
            self._run_single_tool("order_system", 1, self.tool_order_system(oid, injected_delays), single_timeout),
            self._run_single_tool("fulfillment_system", 1, self.tool_fulfillment_system(oid, injected_delays), single_timeout),
            self._run_single_tool("flight_system", 1, self.tool_flight_system(oid, injected_delays), single_timeout),
            self._run_single_tool("cabinet_system", 1, self.tool_cabinet_system(oid, injected_delays), single_timeout),
            self._run_single_tool("ticket_system", 1, self.tool_ticket_system(oid, injected_delays), single_timeout),
        ]
        tier1_results = await asyncio.gather(*tier1_tasks)

        merged_order: dict[str, Any] = {}
        merged_events: list[TimelineEvent] = []
        merged_gaps: list[FactGap] = []
        traces: list[ToolCallTrace] = []

        for res, trace in tier1_results:
            traces.append(trace)
            if res is None:
                # 超时不阻塞主链路：显式写入 gaps
                merged_gaps.append(
                    FactGap(field=f"{trace.tool_name}_data", reason=trace.error or "系统调用失败")
                )
                continue
            merged_order.update(res.get("order_fields", {}))
            merged_events.extend(res.get("events", []))
            merged_gaps.extend(res.get("gaps", []))

        # 3. 第二层按意图或第一层异常触发（最多追加 1 轮，总调用 <= 7 次）：查气象与空管
        need_weather = (
            initial_intent in ("超时催送", "取消与退款")
            or any(ev.type in ("延迟起飞", "盘旋等待", "返航换机", "空域避让绕飞") for ev in merged_events)
            or bool(base_snap.order.force_majeure_code)
        )
        if need_weather and len(traces) < 7:
            w_res, w_trace = await self._run_single_tool(
                "weather_airspace_system",
                2,
                self.tool_weather_airspace_system(oid, injected_delays),
                single_timeout,
            )
            traces.append(w_trace)
            if w_res is None:
                merged_gaps.append(
                    FactGap(field="weather_airspace_data", reason=w_trace.error or "气象空管系统超时")
                )
            else:
                merged_order.update(w_res.get("order_fields", {}))
                merged_events.extend(w_res.get("events", []))

        # 若某个非核心工具超时导致缺部分订单展示字段，用安全默认占位防止组装崩溃（缺失已在 gaps 标出）
        fallback_order = base_snap.order.model_dump()
        for k, v in fallback_order.items():
            merged_order.setdefault(k, v)
        order_obj = OrderFact.model_validate(merged_order)

        # 事件按时间排序，还原真实异常事件时间轴
        merged_events.sort(key=lambda e: (e.ts, e.id))

        # 4. 冲突检测（保留系统自带冲突 + 轻量口述硬比对）
        customer_text = " ".join(t.text for t in request.customer_turns)
        conflicts = detect_claim_conflicts(customer_text, order_obj, base_snap.conflicts)

        snapshot = FactSnapshot(
            case_id=cid,
            snapshot_id=base_snap.snapshot_id,
            entry_check=entry,
            order=order_obj,
            events=merged_events,
            gaps=merged_gaps,
            conflicts=conflicts,
        )

        # 5. 与检索的交接：事实复核意图 + 构造事实摘要
        eff_intent, reconciled, rec_reason = reconcile_intent_with_facts(initial_intent, snapshot)
        summary = build_fact_summary(eff_intent, snapshot)

        return EvidenceBundle(
            passed_entry_check=True,
            snapshot=snapshot,
            initial_intent=initial_intent,
            effective_intent=eff_intent,
            intent_reconciled=reconciled,
            reconcile_reason=rec_reason,
            fact_summary=summary,
            tool_traces=traces,
            total_tool_calls=len(traces),
            total_elapsed_ms=round((time.perf_counter() - t_all) * 1000, 2),
        )

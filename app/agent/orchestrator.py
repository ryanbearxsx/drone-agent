"""
全链路总指挥（Orchestrator）：串联 B-① 入口拦截 -> B-② 意图识别 -> B-③ 三层并发取证 ->
B-④ 四路召回重排 -> B-⑤ LLM 裁定 -> B-⑥ 引用硬校验（不通过重试 1 次，仍不过转人工）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from app.agent.fast_intent import try_fast_classify_intent
from app.agent.llm_gateway import LLMGateway, LLMGatewayError, LLMTimeoutError
from app.agent.prompts import (
    ADJUDICATION_SYSTEM_PROMPT,
    INTENT_SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_adjudication_system_prompt,
    build_adjudication_user_prompt,
    build_intent_user_prompt,
)
from app.agent.validator import validate_adjudication_output
from app.config import settings
from app.kb.store_sqlite import SQLiteKBStore
from app.observability import estimate_cost_cny, generate_trace_id
from app.retrieval.pipeline import RetrievalPipeline
from app.schemas import (
    AdjudicationResult,
    CockpitRequest,
    IntentType,
    RetrievalResult,
)
from app.tools.mock_fulfillment import EvidenceBundle, MockFulfillmentService

VALID_INTENTS: set[str] = {
    "超时催送",
    "取消与退款",
    "未收到餐",
    "餐品洒漏",
    "取餐柜异常",
    "赔付与费用争议",
    "重复投诉与催办",
    "其他 / 无法归类",
}


@dataclass
class AgentRunOutput:
    """一次在线裁定全链路的完整输出（供前端渲染、自动评测和审计落库使用）。"""
    adjudication: AdjudicationResult
    evidence: EvidenceBundle
    retrieval: Optional[RetrievalResult]
    intent_confidence: float
    trace_id: str = ""
    fast_intent_hit: bool = False
    retried_validation: bool = False
    validation_errors_history: list[list[str]] = field(default_factory=list)
    degraded_to_human: bool = False
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    total_elapsed_ms: float = 0.0
    model_id: str = ""
    used_backup_llm: bool = False
    prompt_version: str = PROMPT_VERSION
    kb_version: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_cny: float = 0.0


def _build_entry_reject_adjudication(case_id: str, order_id: str, reason: Optional[str]) -> AdjudicationResult:
    msg_map = {
        "MISSING_ORDER_ID": "未绑定订单号，请坐席先在左栏选择或绑定 16 位美团订单号后再触发副驾。",
        "INVALID_ORDER_ID_FORMAT": f"输入单号「{order_id}」不符合 16 位纯数字美团订单号格式，请核对是否误填了手机尾号或取餐码。",
        "ORDER_NOT_FOUND": f"订单系统中查无此 16 位订单号（{order_id}），请坐席与顾客核对单号。",
        "NOT_DRONE_ORDER": f"订单 {order_id} 属于普通地面配送或到店自取，非无人机配送订单，不进入无人机副驾流程。",
    }
    return AdjudicationResult(
        case_id=case_id,
        order_id=order_id,
        stage_outcome="REJECT_AT_ENTRY",
        intent="入口拦截",
        secondary_intents=[],
        fact_conflict_detected=False,
        conflict_summary="",
        liability="无（范围外/入口拦截）",
        decision_summary=msg_map.get(reason or "", "订单准入校验未通过，请坐席核对后重试。"),
        recommended_action="ACT-REJECT-ENTRY",
        secondary_actions=[],
        refund_amount_fen=0,
        coupon_amount_fen=0,
        compensation_amount_fen=0,
        cited_rule_ids=["RULE-ENTRY-001"],
        cited_sop_ids=[],
        cited_event_ids=[],
        needs_human=False,
        human_reason="",
    )


def _build_transfer_human_fallback(
    case_id: str,
    order_id: str,
    intent: IntentType,
    reason: str,
    evidence: EvidenceBundle,
) -> AdjudicationResult:
    return AdjudicationResult(
        case_id=case_id,
        order_id=order_id,
        stage_outcome="TRANSFER_HUMAN",
        intent=intent,
        secondary_intents=[],
        fact_conflict_detected=bool(evidence.snapshot.conflicts),
        conflict_summary=evidence.snapshot.conflicts[0].system_fact if evidence.snapshot.conflicts else "",
        liability="待人工核实",
        decision_summary=f"系统触发安全兜底转人工（原因：{reason}），已保留完整事实快照与参考材料供坐席人工裁定。",
        recommended_action="ACT-TRANSFER-HUMAN",
        secondary_actions=[],
        refund_amount_fen=0,
        coupon_amount_fen=0,
        compensation_amount_fen=0,
        cited_rule_ids=[],
        cited_sop_ids=[],
        cited_event_ids=[e.id for e in evidence.snapshot.events],
        needs_human=True,
        human_reason=reason,
    )


class CockpitAgentOrchestrator:
    """串联 B-① ~ B-⑥ 的坐席副驾总控类。"""

    def __init__(
        self,
        store: Optional[SQLiteKBStore] = None,
        fulfillment: Optional[MockFulfillmentService] = None,
        gateway: Optional[LLMGateway] = None,
    ) -> None:
        self.store = store or SQLiteKBStore()
        self.fulfillment = fulfillment or MockFulfillmentService()
        self.retrieval_pipeline = RetrievalPipeline(self.store)
        self.gateway = gateway or LLMGateway()
        self.action_whitelist = self.store.get_action_whitelist()

    async def _classify_intent(
        self,
        request: CockpitRequest,
        llm_timeout_sec: float,
    ) -> tuple[IntentType, float, list[IntentType], int, int]:
        """B-② 意图识别：调主模型 Qwen2.5-32B 极短 JSON 判 8 类一级意图。"""
        res = await self.gateway.chat_json(
            system_prompt=INTENT_SYSTEM_PROMPT,
            user_prompt=build_intent_user_prompt(request),
            temperature=0.0,
            max_tokens=120,
            timeout_sec=llm_timeout_sec,
        )
        obj = res.parsed_json or {}
        raw_intent = str(obj.get("intent", "")).strip()
        if raw_intent not in VALID_INTENTS:
            raw_intent = "其他 / 无法归类"
        conf = float(obj.get("confidence", 0.85))
        sec = [s for s in (obj.get("secondary_intents") or []) if s in VALID_INTENTS and s != raw_intent]
        return raw_intent, conf, sec, res.prompt_tokens, res.completion_tokens  # type: ignore

    async def run_adjudication(
        self,
        request: CockpitRequest,
        case_id: str = "LIVE",
        override_intent: Optional[IntentType] = None,
        use_remote_retrieval: bool = True,
        llm_timeout_sec: Optional[float] = None,
        rerank_timeout_ms: Optional[int] = None,
        retrieval_timeout_sec: Optional[float] = None,
        e2e_timeout_sec: Optional[float] = None,
        mock_llm_responses: Optional[list[dict[str, Any]]] = None,
        enable_fast_intent: Optional[bool] = None,
        skip_validation: bool = False,
        fault_mode: Optional[str] = None,
        progress_cb: Optional[Any] = None,
    ) -> AgentRunOutput:
        """
        执行一次完整的坐席副驾裁定建议流程（B-① 到 B-⑥）。
        支持快速意图通道开关（enable_fast_intent）、消融校验开关（skip_validation）、故障注入（fault_mode）
        与 SSE 实时阶段回调（progress_cb）。
        """
        async def emit(stage: str, message: str, extra: Optional[dict[str, Any]] = None) -> None:
            if progress_cb is not None:
                payload = {"stage": stage, "message": message, **(extra or {})}
                res = progress_cb(payload)
                if hasattr(res, "__await__"):
                    await res

        t_total = time.perf_counter()
        trace_id = generate_trace_id()
        timings: dict[str, float] = {}
        total_pt = 0
        total_ct = 0
        fast_hit = False
        use_fast = settings.enable_fast_intent if enable_fast_intent is None else enable_fast_intent
        llm_t = llm_timeout_sec if llm_timeout_sec is not None else settings.llm_timeout_seconds
        e2e_t = e2e_timeout_sec if e2e_timeout_sec is not None else settings.end_to_end_timeout_seconds
        kb_ver = self.store.get_active_version()

        # ---------------- B-① 入口订单准入拦截 ----------------
        t0 = time.perf_counter()
        entry = self.fulfillment.check_entry(request)
        timings["entry_check_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        await emit("entry_check", "B-① 16位订单号准入校验完成", {"passed": entry.order_exists and entry.is_drone_order, "elapsed_ms": timings["entry_check_ms"]})
        if not (entry.order_exists and entry.is_drone_order):
            ev = await self.fulfillment.gather_evidence(request, initial_intent="入口拦截", case_id=case_id)
            adj = _build_entry_reject_adjudication(case_id, request.order_id.strip(), entry.reject_reason)
            return AgentRunOutput(
                adjudication=adj,
                evidence=ev,
                retrieval=None,
                intent_confidence=1.0,
                trace_id=trace_id,
                fast_intent_hit=False,
                stage_timings_ms=timings,
                total_elapsed_ms=round((time.perf_counter() - t_total) * 1000, 2),
                kb_version=kb_ver,
                estimated_cost_cny=0.0,
            )

        # ---------------- B-② 意图识别（高置信快速通道优先，模糊/冲突走 Qwen2.5-32B）----------------
        t0 = time.perf_counter()
        sec_intents: list[IntentType] = []
        if override_intent is not None:
            initial_intent: IntentType = override_intent
            intent_conf = 1.0
        else:
            fast_res = try_fast_classify_intent(request) if use_fast else None
            if fast_res is not None:
                initial_intent, intent_conf, sec_intents = fast_res
                fast_hit = True
            else:
                try:
                    initial_intent, intent_conf, sec_intents, pt, ct = await self._classify_intent(request, llm_t)
                    total_pt += pt
                    total_ct += ct
                except (LLMTimeoutError, LLMGatewayError) as exc:
                    ev = await self.fulfillment.gather_evidence(request, initial_intent="其他 / 无法归类", case_id=case_id)
                    fb = _build_transfer_human_fallback(case_id, request.order_id.strip(), "其他 / 无法归类", str(exc), ev)
                    timings["intent_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    return AgentRunOutput(
                        adjudication=fb,
                        evidence=ev,
                        retrieval=None,
                        intent_confidence=0.0,
                        trace_id=trace_id,
                        fast_intent_hit=False,
                        degraded_to_human=True,
                        stage_timings_ms=timings,
                        total_elapsed_ms=round((time.perf_counter() - t_total) * 1000, 2),
                        kb_version=kb_ver,
                        estimated_cost_cny=estimate_cost_cny(settings.llm_model, total_pt, total_ct),
                    )
        timings["intent_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        await emit("intent", f"B-② 一级意图识别完成：{initial_intent}", {"intent": initial_intent, "fast_hit": fast_hit, "elapsed_ms": timings["intent_ms"]})

        # ---------------- B-③ 三层并发取证 + 事实复核意图 ----------------
        t0 = time.perf_counter()
        evidence = await self.fulfillment.gather_evidence(request, initial_intent=initial_intent, case_id=case_id)
        timings["facts_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        await emit(
            "facts",
            f"B-③ 三层并发取证完成（调用 {evidence.total_tool_calls} 次，冲突 {len(evidence.snapshot.conflicts)} 项）",
            {"effective_intent": evidence.effective_intent, "reconciled": evidence.intent_reconciled, "elapsed_ms": timings["facts_ms"]},
        )

        # ---------------- B-④ 四路召回 + RRF + 重排 + 配额组装 ----------------
        t0 = time.perf_counter()
        retrieval, _ = await self.retrieval_pipeline.retrieve(
            evidence=evidence,
            use_remote_models=use_remote_retrieval,
            rerank_timeout_ms=rerank_timeout_ms,
            retrieval_timeout_sec=retrieval_timeout_sec,
        )
        timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        await emit(
            "retrieval",
            f"B-④ 四路召回与重排完成（命中 {len(retrieval.materials)} 条材料），正在生成裁定建议...",
            {"material_count": len(retrieval.materials), "degraded": retrieval.degraded, "elapsed_ms": timings["retrieval_ms"]},
        )

        # 若 3 轮无 A 级适用规则 -> 合法输出转人工，不硬调裁定模型编结论
        if not retrieval.has_applicable_rule:
            fb = _build_transfer_human_fallback(
                case_id, request.order_id.strip(), initial_intent, "检索 3 轮无适用 A 级规则，按规转人工", evidence
            )
            return AgentRunOutput(
                adjudication=fb,
                evidence=evidence,
                retrieval=retrieval,
                intent_confidence=intent_conf,
                degraded_to_human=True,
                stage_timings_ms=timings,
                total_elapsed_ms=round((time.perf_counter() - t_total) * 1000, 2),
                kb_version=kb_ver,
                prompt_tokens=total_pt,
                completion_tokens=total_ct,
            )

        # ---------------- B-⑤ LLM 裁定 + B-⑥ 引用硬校验（不通过带错重试 1 次）----------------
        t0 = time.perf_counter()
        llm_accum_ms = 0.0
        val_accum_ms = 0.0
        retry_errors: Optional[list[str]] = None
        err_history: list[list[str]] = []
        used_backup = False
        model_id = settings.llm_model
        final_adj: Optional[AdjudicationResult] = None
        retried = False
        max_attempts = 1 if skip_validation else 2

        for attempt in range(max_attempts):
            # 端到端总时延红线检查
            if (time.perf_counter() - t_total) > e2e_t:
                fb = _build_transfer_human_fallback(
                    case_id, request.order_id.strip(), initial_intent, f"端到端超过 {e2e_t}s 预算降级转人工", evidence
                )
                timings["llm_adjudicate_ms"] = round(llm_accum_ms, 2)
                timings["validate_ms"] = round(val_accum_ms, 2)
                timings["adjudicate_and_validate_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return AgentRunOutput(
                    adjudication=fb,
                    evidence=evidence,
                    retrieval=retrieval,
                    intent_confidence=intent_conf,
                    trace_id=trace_id,
                    fast_intent_hit=fast_hit,
                    retried_validation=retried,
                    validation_errors_history=err_history,
                    degraded_to_human=True,
                    stage_timings_ms=timings,
                    total_elapsed_ms=round((time.perf_counter() - t_total) * 1000, 2),
                    model_id=model_id,
                    used_backup_llm=used_backup,
                    kb_version=kb_ver,
                    prompt_tokens=total_pt,
                    completion_tokens=total_ct,
                    estimated_cost_cny=estimate_cost_cny(model_id, total_pt, total_ct),
                )

            if attempt == 1:
                retried = True

            t_llm = time.perf_counter()
            if mock_llm_responses is not None:
                raw_json = mock_llm_responses[min(attempt, len(mock_llm_responses) - 1)]
                model_id = "mock_test_llm"
            else:
                sys_prompt = build_adjudication_system_prompt(self.action_whitelist)
                user_prompt = build_adjudication_user_prompt(
                    request=request,
                    evidence=evidence,
                    retrieval=retrieval,
                    action_whitelist=self.action_whitelist,
                    retry_errors=retry_errors,
                    include_action_whitelist=False,
                )
                try:
                    llm_res = await self.gateway.chat_json(
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        temperature=settings.llm_temperature,
                        max_tokens=900,
                        timeout_sec=llm_t,
                        fault_mode=fault_mode,
                    )
                    raw_json = llm_res.parsed_json
                    model_id = llm_res.model_id
                    used_backup = used_backup or llm_res.used_backup
                    total_pt += llm_res.prompt_tokens
                    total_ct += llm_res.completion_tokens
                except (LLMTimeoutError, LLMGatewayError) as exc:
                    llm_accum_ms += (time.perf_counter() - t_llm) * 1000
                    fb = _build_transfer_human_fallback(
                        case_id, request.order_id.strip(), initial_intent, str(exc), evidence
                    )
                    timings["llm_adjudicate_ms"] = round(llm_accum_ms, 2)
                    timings["validate_ms"] = round(val_accum_ms, 2)
                    timings["adjudicate_and_validate_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    return AgentRunOutput(
                        adjudication=fb,
                        evidence=evidence,
                        retrieval=retrieval,
                        intent_confidence=intent_conf,
                        trace_id=trace_id,
                        fast_intent_hit=fast_hit,
                        retried_validation=retried,
                        validation_errors_history=err_history,
                        degraded_to_human=True,
                        stage_timings_ms=timings,
                        total_elapsed_ms=round((time.perf_counter() - t_total) * 1000, 2),
                        model_id=model_id,
                        used_backup_llm=used_backup,
                        kb_version=kb_ver,
                        prompt_tokens=total_pt,
                        completion_tokens=total_ct,
                        estimated_cost_cny=estimate_cost_cny(model_id, total_pt, total_ct),
                    )
            llm_accum_ms += (time.perf_counter() - t_llm) * 1000

            # 第 ⑥ 步硬校验（支持消融实验 skip_validation=True 对比裸模型表现）
            t_val = time.perf_counter()
            if skip_validation:
                try:
                    payload = dict(raw_json or {})
                    payload["case_id"] = case_id
                    payload["order_id"] = request.order_id.strip()
                    validated = AdjudicationResult.model_validate(payload)
                    errs = []
                except Exception as exc:
                    validated = None
                    errs = [f"裸模型 JSON 解析失败: {exc}"]
            else:
                validated, errs = validate_adjudication_output(
                    raw_json=raw_json,
                    case_id=case_id,
                    order_id=request.order_id.strip(),
                    evidence=evidence,
                    retrieval=retrieval,
                    action_whitelist=self.action_whitelist,
                )
            val_accum_ms += (time.perf_counter() - t_val) * 1000

            if validated is not None:
                if not validated.secondary_intents and sec_intents:
                    validated.secondary_intents = sec_intents
                final_adj = validated
                break
            err_history.append(errs)
            retry_errors = errs

        timings["llm_adjudicate_ms"] = round(llm_accum_ms, 2)
        timings["validate_ms"] = round(val_accum_ms, 2)
        timings["adjudicate_and_validate_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 重试一次仍不通过 -> 强制安全降级转人工（绝不把幻觉放给坐席）
        if final_adj is None:
            reason = f"第 ⑥ 步引用/算术硬校验重试 1 次仍未通过：{'；'.join(err_history[-1])}"
            fb = _build_transfer_human_fallback(case_id, request.order_id.strip(), initial_intent, reason, evidence)
            return AgentRunOutput(
                adjudication=fb,
                evidence=evidence,
                retrieval=retrieval,
                intent_confidence=intent_conf,
                trace_id=trace_id,
                fast_intent_hit=fast_hit,
                retried_validation=retried,
                validation_errors_history=err_history,
                degraded_to_human=True,
                stage_timings_ms=timings,
                total_elapsed_ms=round((time.perf_counter() - t_total) * 1000, 2),
                model_id=model_id,
                used_backup_llm=used_backup,
                kb_version=kb_ver,
                prompt_tokens=total_pt,
                completion_tokens=total_ct,
                estimated_cost_cny=estimate_cost_cny(model_id, total_pt, total_ct),
            )

        return AgentRunOutput(
            adjudication=final_adj,
            evidence=evidence,
            retrieval=retrieval,
            intent_confidence=intent_conf,
            trace_id=trace_id,
            fast_intent_hit=fast_hit,
            retried_validation=retried,
            validation_errors_history=err_history,
            degraded_to_human=False,
            stage_timings_ms=timings,
            total_elapsed_ms=round((time.perf_counter() - t_total) * 1000, 2),
            model_id=model_id,
            used_backup_llm=used_backup,
            kb_version=kb_ver,
            prompt_tokens=total_pt,
            completion_tokens=total_ct,
            estimated_cost_cny=estimate_cost_cny(model_id, total_pt, total_ct),
        )

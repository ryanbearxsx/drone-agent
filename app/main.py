"""
FastAPI 启动入口：托管座舱双栏演示网页并提供完整在线裁定与坐席确认执行 API。

启动方式（在项目根目录执行）：
    "D:\Program Files\Python\Python\python.exe" -m uvicorn app.main:app --app-dir coding --host 127.0.0.1 --port 8000
启动后浏览器打开：http://127.0.0.1:8000
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agent.orchestrator import CockpitAgentOrchestrator
from app.config import PROJECT_ROOT, settings
from app.feedback.ledger import FeedbackLedgerStore
from app.kb.loader import load_kb_from_disk
from app.kb.store_sqlite import SQLiteKBStore
from app.schemas import AdjudicationResult, CockpitRequest, SeatConfirmRequest

app = FastAPI(
    title="美团无人机履约智能客服（坐席副驾）",
    version="1.0.0",
    description="面向一线座舱客服的 Copilot：16 位订单准入校验 + 三层并发取证 + 四路召回重排 + 引用硬校验 + 幂等执行",
)

# 初始化核心单例（如果本地 SQLite 还没导库，自动首次导入）
kb_store = SQLiteKBStore()
try:
    kb_store.get_active_version()
except RuntimeError:
    bundle = load_kb_from_disk(use_remote_embedding=True)
    kb_store.ingest_bundle(bundle, env_channel="prod", updated_by="auto_boot")

orchestrator = CockpitAgentOrchestrator(store=kb_store)
ledger_store = FeedbackLedgerStore()

# 缓存最近一次每单的裁定结果（供 B-⑧ 坐席确认与 B-⑨ 幂等执行比对）
_LAST_ADJUDICATION_CACHE: dict[str, AdjudicationResult] = {}

STATIC_INDEX = PROJECT_ROOT / "app" / "static" / "index.html"


class AdjudicateApiRequest(BaseModel):
    case_id: str = Field(default="LIVE")
    request: CockpitRequest
    use_remote_retrieval: bool = Field(default=True, description="是否启用云端 BGE-M3 与 bge-reranker")
    llm_timeout_sec: float = Field(default=15.0, ge=0.1, le=60.0)
    rerank_timeout_ms: int = Field(default=2500, ge=50, le=10000)
    retrieval_timeout_sec: float = Field(default=5.0, ge=0.5, le=20.0)
    e2e_timeout_sec: float = Field(default=30.0, ge=1.0, le=90.0)


@app.get("/", include_in_schema=False)
def serve_cockpit_ui() -> FileResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="未找到前端页面 app/static/index.html")
    return FileResponse(str(STATIC_INDEX))


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "ok": True,
        "kb_version": kb_store.get_active_version(),
        "storage_backend": settings.kb_storage_backend,
        "llm_model": settings.llm_model,
        "rerank_model": settings.rerank_model,
        "mock_llm_mode": settings.is_mock_llm_mode,
        "action_whitelist": orchestrator.action_whitelist,
    }


@app.get("/api/cases")
def list_preset_cases() -> dict[str, Any]:
    """返回 105 条预置座舱测试题，方便前端下拉一键载入演示。"""
    q_file = settings.eval_path / "105_cockpit_queries.jsonl"
    if not q_file.exists():
        return {"total": 0, "cases": []}
    cases = [
        json.loads(line)
        for line in q_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"total": len(cases), "cases": cases}


@app.post("/api/adjudicate")
async def run_adjudicate(body: AdjudicateApiRequest) -> dict[str, Any]:
    """执行完整 B-① ~ B-⑥ 裁定建议流程，返回裁定卡片、证据快照、可溯源规则原文与耗时明细。"""
    out = await orchestrator.run_adjudication(
        request=body.request,
        case_id=body.case_id,
        use_remote_retrieval=body.use_remote_retrieval,
        llm_timeout_sec=body.llm_timeout_sec,
        rerank_timeout_ms=body.rerank_timeout_ms,
        retrieval_timeout_sec=body.retrieval_timeout_sec,
        e2e_timeout_sec=body.e2e_timeout_sec,
    )
    _LAST_ADJUDICATION_CACHE[body.case_id] = out.adjudication

    return {
        "ok": True,
        "case_id": body.case_id,
        "adjudication": out.adjudication.model_dump(),
        "evidence": {
            "passed_entry_check": out.evidence.passed_entry_check,
            "initial_intent": out.evidence.initial_intent,
            "effective_intent": out.evidence.effective_intent,
            "intent_reconciled": out.evidence.intent_reconciled,
            "reconcile_reason": out.evidence.reconcile_reason,
            "fact_summary": out.evidence.fact_summary,
            "total_tool_calls": out.evidence.total_tool_calls,
            "snapshot": out.evidence.snapshot.model_dump(),
            "tool_traces": [
                {
                    "tool_name": t.tool_name,
                    "tier": t.tier,
                    "elapsed_ms": t.elapsed_ms,
                    "timed_out": t.timed_out,
                    "error": t.error,
                }
                for t in out.evidence.tool_traces
            ],
        },
        "retrieval": out.retrieval.model_dump() if out.retrieval else None,
        "meta": {
            "intent_confidence": out.intent_confidence,
            "retried_validation": out.retried_validation,
            "validation_errors_history": out.validation_errors_history,
            "degraded_to_human": out.degraded_to_human,
            "stage_timings_ms": out.stage_timings_ms,
            "total_elapsed_ms": out.total_elapsed_ms,
            "model_id": out.model_id,
            "used_backup_llm": out.used_backup_llm,
            "prompt_version": out.prompt_version,
            "kb_version": out.kb_version,
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
        },
    }


@app.post("/api/confirm")
def confirm_and_execute(confirm: SeatConfirmRequest) -> dict[str, Any]:
    """B-⑧ 坐席确认（采纳/修改必填理由/否决必填理由）-> 参数二次复核 -> B-⑨ 幂等执行回执。"""
    adj = _LAST_ADJUDICATION_CACHE.get(confirm.case_id)
    if adj is None:
        raise HTTPException(
            status_code=404,
            detail=f"未找到 case_id={confirm.case_id} 的最近裁定记录，请先点击「生成裁定建议」",
        )
    try:
        receipt = ledger_store.confirm_and_execute(
            confirm=confirm,
            adjudication=adj,
            action_whitelist=orchestrator.action_whitelist,
            dry_run=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"ok": True, "receipt": receipt.model_dump()}


@app.get("/api/divergences")
def get_divergences() -> dict[str, Any]:
    rows = ledger_store.list_divergences()
    return {"total": len(rows), "records": rows[:50]}

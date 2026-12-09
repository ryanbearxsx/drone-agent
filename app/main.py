"""
FastAPI 启动入口：托管座舱双栏演示网页并提供生产级在线裁定（同步 + SSE 流式）、幂等确认与实时监控 API。

启动方式（在项目根目录执行）：
    python -m uvicorn app.main:app --app-dir coding --host 127.0.0.1 --port 8000
启动后浏览器打开：http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agent.orchestrator import AgentRunOutput, CockpitAgentOrchestrator
from app.config import PROJECT_ROOT, settings
from app.feedback.ledger import FeedbackLedgerStore
from app.kb.loader import load_kb_from_disk
from app.kb.store_pgvector import PGVectorKBStore
from app.kb.store_sqlite import SQLiteKBStore
from app.observability import RequestTraceRecord, telemetry
from app.schemas import CockpitRequest, SeatConfirmRequest

TZ = timezone(timedelta(hours=8))


def create_kb_store() -> SQLiteKBStore | PGVectorKBStore:
    """按 .env 的 KB_STORAGE_BACKEND 零改动切换 SQLite / PostgreSQL+pgvector 存储后端。"""
    if settings.kb_storage_backend == "pgvector":
        return PGVectorKBStore(dsn=settings.pg_dsn)
    return SQLiteKBStore()


# 初始化核心单例（如果目标库还没导库，自动首次导入）
kb_store = create_kb_store()
try:
    kb_store.get_active_version()
except RuntimeError:
    bundle = load_kb_from_disk(use_remote_embedding=True)
    kb_store.ingest_bundle(bundle, env_channel="prod", updated_by="auto_boot")

orchestrator = CockpitAgentOrchestrator(store=kb_store)
ledger_store = FeedbackLedgerStore()

# 生产级过载保护信号量（防止突发并发打垮下游连接池）
_INFLIGHT_SEM = asyncio.Semaphore(settings.max_inflight_requests)

STATIC_INDEX = PROJECT_ROOT / "app" / "static" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """生产级优雅启停：停机时显式关闭 LLM 与 Rerank HTTP 长连接池，避免连接泄漏。"""
    yield
    await orchestrator.gateway.aclose()
    await orchestrator.retrieval_pipeline.aclose()


app = FastAPI(
    title="美团无人机履约智能客服（坐席副驾）",
    version="1.2.0",
    description="面向一线座舱客服的 Copilot：16 位订单准入校验 + 三层并发取证 + 四路召回重排 + 引用硬校验 + 原子幂等执行 + SSE 流式推送 + 全链路监控",
    lifespan=lifespan,
)


def verify_api_token(x_api_token: Optional[str] = Header(default=None, alias="X-API-Token")) -> None:
    """轻量级生产接口鉴权（.env 未配 API_AUTH_TOKEN 时本地免鉴权；配置后强制校验请求头防越权）。"""
    expected = settings.api_auth_token.strip()
    if expected and (x_api_token or "").strip() != expected:
        raise HTTPException(status_code=401, detail="坐席鉴权失败：缺少或错误的 X-API-Token")


class AdjudicateApiRequest(BaseModel):
    case_id: str = Field(default="LIVE")
    request: CockpitRequest
    use_remote_retrieval: bool = Field(default=True, description="是否启用云端 BGE-M3 与 bge-reranker")
    enable_fast_intent: Optional[bool] = Field(default=None, description="是否启用高置信意图快速通道")
    llm_timeout_sec: float = Field(default=15.0, ge=0.1, le=60.0)
    rerank_timeout_ms: int = Field(default=2500, ge=50, le=10000)
    retrieval_timeout_sec: float = Field(default=5.0, ge=0.5, le=20.0)
    e2e_timeout_sec: float = Field(default=30.0, ge=1.0, le=90.0)


def _format_adjudicate_response(body: AdjudicateApiRequest, out: AgentRunOutput) -> dict[str, Any]:
    """统一持久化裁定快照、写入脱敏 Trace 并拼装前端响应体。"""
    ledger_store.save_adjudication_snapshot(
        case_id=body.case_id,
        adjudication=out.adjudication,
        trace_id=out.trace_id,
        kb_version=out.kb_version,
    )
    telemetry.record(
        RequestTraceRecord(
            trace_id=out.trace_id,
            timestamp=datetime.now(TZ).isoformat(),
            case_id=body.case_id,
            order_id=body.request.order_id.strip(),
            stage_outcome=out.adjudication.stage_outcome,
            model_id=out.model_id or settings.llm_model,
            used_backup_llm=out.used_backup_llm,
            fast_intent_hit=out.fast_intent_hit,
            retried_validation=out.retried_validation,
            degraded_to_human=out.degraded_to_human,
            total_elapsed_ms=out.total_elapsed_ms,
            stage_timings_ms=out.stage_timings_ms,
            prompt_tokens=out.prompt_tokens,
            completion_tokens=out.completion_tokens,
            estimated_cost_cny=out.estimated_cost_cny,
            http_status=200,
        )
    )
    return {
        "ok": True,
        "trace_id": out.trace_id,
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
            "trace_id": out.trace_id,
            "intent_confidence": out.intent_confidence,
            "fast_intent_hit": out.fast_intent_hit,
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
            "estimated_cost_cny": out.estimated_cost_cny,
        },
    }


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
        "max_inflight_requests": settings.max_inflight_requests,
        "enable_fast_intent": settings.enable_fast_intent,
        "auth_enabled": bool(settings.api_auth_token.strip()),
        "action_whitelist": orchestrator.action_whitelist,
    }


@app.get("/api/metrics", dependencies=[Depends(verify_api_token)])
def get_runtime_metrics() -> dict[str, Any]:
    """生产级实时可观测性聚合指标（P50/P95/P99、分阶段耗时、降级率、快速意图命中率、单均 Token 与估算成本）。"""
    return {
        "ok": True,
        "kb_version": kb_store.get_active_version(),
        "metrics": telemetry.summary(),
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


@app.post("/api/adjudicate", dependencies=[Depends(verify_api_token)])
async def run_adjudicate(body: AdjudicateApiRequest) -> dict[str, Any]:
    """执行完整 B-① ~ B-⑥ 裁定建议流程，持久化裁定快照，并写入脱敏 Trace 日志。"""
    try:
        await asyncio.wait_for(_INFLIGHT_SEM.acquire(), timeout=0.2)
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=429,
            detail=f"当前在途请求已达过载护栏上限({settings.max_inflight_requests})，请稍后重试或转人工处理",
        ) from exc

    try:
        out = await orchestrator.run_adjudication(
            request=body.request,
            case_id=body.case_id,
            use_remote_retrieval=body.use_remote_retrieval,
            enable_fast_intent=body.enable_fast_intent,
            llm_timeout_sec=body.llm_timeout_sec,
            rerank_timeout_ms=body.rerank_timeout_ms,
            retrieval_timeout_sec=body.retrieval_timeout_sec,
            e2e_timeout_sec=body.e2e_timeout_sec,
        )
    finally:
        _INFLIGHT_SEM.release()

    return _format_adjudicate_response(body, out)


@app.post("/api/adjudicate/stream", dependencies=[Depends(verify_api_token)])
async def run_adjudicate_stream(body: AdjudicateApiRequest) -> StreamingResponse:
    """
    SSE 流式阶段推送接口：毫秒级实时向坐席推送 B-①准入 -> B-②意图 -> B-③取证 -> B-④召回 -> 最终裁定卡片，
    消除大模型生成期间坐席干等白屏的体感延迟。
    """
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    async def on_progress(event: dict[str, Any]) -> None:
        await queue.put(f"event: progress\ndata: {json.dumps(event, ensure_ascii=False)}\n\n")

    async def worker() -> None:
        acquired = False
        try:
            await asyncio.wait_for(_INFLIGHT_SEM.acquire(), timeout=0.2)
            acquired = True
            out = await orchestrator.run_adjudication(
                request=body.request,
                case_id=body.case_id,
                use_remote_retrieval=body.use_remote_retrieval,
                enable_fast_intent=body.enable_fast_intent,
                llm_timeout_sec=body.llm_timeout_sec,
                rerank_timeout_ms=body.rerank_timeout_ms,
                retrieval_timeout_sec=body.retrieval_timeout_sec,
                e2e_timeout_sec=body.e2e_timeout_sec,
                progress_cb=on_progress,
            )
            final_payload = _format_adjudicate_response(body, out)
            await queue.put(f"event: result\ndata: {json.dumps(final_payload, ensure_ascii=False)}\n\n")
        except asyncio.TimeoutError:
            err = {"detail": f"当前在途请求已达过载护栏上限({settings.max_inflight_requests})"}
            await queue.put(f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n")
        except Exception as exc:
            err = {"detail": str(exc)}
            await queue.put(f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n")
        finally:
            if acquired:
                _INFLIGHT_SEM.release()
            await queue.put(None)

    async def event_generator() -> AsyncIterator[str]:
        task = asyncio.create_task(worker())
        try:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/confirm", dependencies=[Depends(verify_api_token)])
def confirm_and_execute(confirm: SeatConfirmRequest) -> dict[str, Any]:
    """B-⑧ 坐席确认（采纳/修改必填理由/否决必填理由）-> 参数二次复核 -> B-⑨ 原子幂等执行回执。"""
    adj = ledger_store.get_adjudication_snapshot(confirm.case_id)
    if adj is None:
        raise HTTPException(
            status_code=404,
            detail=f"未找到 case_id={confirm.case_id} 的已持久化裁定快照，请先点击「生成裁定建议」",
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


@app.get("/api/divergences", dependencies=[Depends(verify_api_token)])
def get_divergences() -> dict[str, Any]:
    rows = ledger_store.list_divergences()
    return {"total": len(rows), "records": rows[:50]}

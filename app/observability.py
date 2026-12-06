"""
生产级可观测性模块（Tracing + 分阶段时延指标 + Token 成本核算）。

核心能力：
1. 为每笔裁定请求分配全局 trace_id，记录 7 阶段耗时、Token 用量、估算成本（人民币）、降级/重试标记；
2. 内存环形缓冲（最近 2,000 条）+ JSONL 审计日志落盘（coding/data/request_traces.jsonl）；
3. 提供实时聚合指标（P50/P95/P99、分阶段均耗时、降级率、快速意图命中率、单均成本），供 GET /api/metrics 暴露。
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import PROJECT_ROOT

TZ = timezone(timedelta(hours=8))

# 硅基流动公开参考单价（元 / 百万 Tokens），用于成本核算与方案测算
MODEL_PRICING_CNY_PER_1M: dict[str, tuple[float, float]] = {
    "Qwen/Qwen2.5-32B-Instruct": (1.26, 1.26),   # (input, output)
    "deepseek-ai/DeepSeek-V3": (2.00, 8.00),
    "mock_test_llm": (0.0, 0.0),
}


def generate_trace_id() -> str:
    return f"tr-{uuid.uuid4().hex[:12]}"


def mask_order_id(order_id: str) -> str:
    """订单号脱敏（审计日志保留前 6 位 + 后 4 位，防明文 PII 落盘泄漏）。"""
    oid = (order_id or "").strip()
    if len(oid) >= 10:
        return f"{oid[:6]}{'*' * (len(oid) - 10)}{oid[-4:]}"
    return oid


def estimate_cost_cny(model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_CNY_PER_1M.get(model_id, (1.26, 1.26))
    cost = (prompt_tokens / 1_000_000.0) * in_price + (completion_tokens / 1_000_000.0) * out_price
    return round(cost, 6)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 2)


@dataclass
class RequestTraceRecord:
    trace_id: str
    timestamp: str
    case_id: str
    order_id: str
    stage_outcome: str
    model_id: str
    used_backup_llm: bool
    fast_intent_hit: bool
    retried_validation: bool
    degraded_to_human: bool
    total_elapsed_ms: float
    stage_timings_ms: dict[str, float]
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_cny: float
    http_status: int = 200


class TelemetryRegistry:
    """线程安全的轻量级指标与链路追踪注册器。"""

    def __init__(self, log_path: Optional[Path] = None, max_items: int = 2000) -> None:
        self.log_path = log_path or (PROJECT_ROOT / "data" / "request_traces.jsonl")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._records: deque[RequestTraceRecord] = deque(maxlen=max_items)

    def record(self, rec: RequestTraceRecord, persist: bool = True) -> None:
        with self._lock:
            self._records.append(rec)
            if persist:
                safe_dict = asdict(rec)
                safe_dict["order_id"] = mask_order_id(rec.order_id)
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(safe_dict, ensure_ascii=False) + "\n")

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._records)
        n = len(items)
        if n == 0:
            return {
                "total_requests": 0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "degraded_rate": 0.0,
                "retry_rate": 0.0,
                "fast_intent_hit_rate": 0.0,
                "avg_prompt_tokens": 0.0,
                "avg_completion_tokens": 0.0,
                "avg_cost_cny": 0.0,
                "avg_cost_fen": 0.0,
                "stage_avg_ms": {},
            }

        totals = [r.total_elapsed_ms for r in items]
        stage_sums: dict[str, list[float]] = {}
        for r in items:
            for k, v in r.stage_timings_ms.items():
                stage_sums.setdefault(k, []).append(v)

        avg_cost = sum(r.estimated_cost_cny for r in items) / n
        return {
            "total_requests": n,
            "error_rate": round(sum(1 for r in items if r.http_status >= 400) / n, 4),
            "p50_ms": _percentile(totals, 0.50),
            "p95_ms": _percentile(totals, 0.95),
            "p99_ms": _percentile(totals, 0.99),
            "avg_ms": round(sum(totals) / n, 2),
            "degraded_rate": round(sum(1 for r in items if r.degraded_to_human) / n, 4),
            "retry_rate": round(sum(1 for r in items if r.retried_validation) / n, 4),
            "backup_llm_rate": round(sum(1 for r in items if r.used_backup_llm) / n, 4),
            "fast_intent_hit_rate": round(sum(1 for r in items if r.fast_intent_hit) / n, 4),
            "avg_prompt_tokens": round(sum(r.prompt_tokens for r in items) / n, 1),
            "avg_completion_tokens": round(sum(r.completion_tokens for r in items) / n, 1),
            "avg_cost_cny": round(avg_cost, 6),
            "avg_cost_fen": round(avg_cost * 100.0, 4),
            "stage_avg_ms": {k: round(sum(vs) / len(vs), 2) for k, vs in stage_sums.items()},
        }


telemetry = TelemetryRegistry()

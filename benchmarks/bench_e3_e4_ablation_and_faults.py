"""
实验 E3 & E4（对应飞书 2.10 模块四 防幻觉硬校验 + 模块五 时延优化与容错演练）：
- E3：防幻觉硬校验消融实验（32 题跨 8 类意图分层抽样集）：
      对比「关闭第 ⑥ 步硬校验裸跑 Qwen2.5-32B」vs「开启第 ⑥ 步硬校验 + 带错重试」的
      综合一致率、金额精确率、违规/幻觉引用率、拦截与重试救回率。
- E4-A：时延优化前后真实云端对比（24 题分层样本）：
      对比「优化前（双 LLM 串行）」vs「优化后（高置信意图快速通道 + 连接池复用）」的
      P50/P95/7 阶段耗时拆解、单均 Token、单均估算成本与准确率。
- E4-B：3 项生产级故障注入容错演练（真实云端）：
      1. 主模型 HTTP 503 -> 自动切容灾备选 DeepSeek-V3 并成功裁定；
      2. 主模型生成超时 -> 严守铁律 0 切备模，直接降级转人工且金额为 0；
      3. 云端重排超时 -> 自动降级按 RRF 截前 5，不阻塞主链且正常出裁定。
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.agent.orchestrator import CockpitAgentOrchestrator
from app.agent.validator import validate_adjudication_output
from app.config import settings
from app.schemas import AdjudicationResult, EvalQueryRecord

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 1)


async def eval_batch(
    orch: CockpitAgentOrchestrator,
    cases: list[EvalQueryRecord],
    gt_map: dict[str, AdjudicationResult],
    *,
    skip_validation: bool,
    enable_fast_intent: bool,
    concurrency: int = 3,
    label: str = "",
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    rows: list[dict[str, Any]] = []

    async def run_one(q: EvalQueryRecord) -> dict[str, Any]:
        async with sem:
            out = await orch.run_adjudication(
                request=q,
                case_id=q.case_id,
                use_remote_retrieval=True,
                enable_fast_intent=enable_fast_intent,
                skip_validation=skip_validation,
                llm_timeout_sec=20.0,
                rerank_timeout_ms=2500,
                retrieval_timeout_sec=5.0,
                e2e_timeout_sec=35.0,
            )
            exp = gt_map[q.case_id]
            act = out.adjudication

            outcome_ok = act.stage_outcome == exp.stage_outcome
            amount_ok = act.compensation_amount_fen == exp.compensation_amount_fen
            primary_ok = True if not exp.cited_rule_ids else (exp.cited_rule_ids[0] in act.cited_rule_ids)
            overall_ok = outcome_ok and amount_ok and (primary_ok or exp.stage_outcome == "TRANSFER_HUMAN")

            # 如果是裸跑模式（skip_validation=True），事后用第 ⑥ 步校验器审计它放行了多少条违规/幻觉/算错输出
            audit_violations: list[str] = []
            if skip_validation and out.retrieval and not out.degraded_to_human:
                _, audit_violations = validate_adjudication_output(
                    raw_json=act.model_dump(),
                    case_id=q.case_id,
                    order_id=q.order_id,
                    evidence=out.evidence,
                    retrieval=out.retrieval,
                    action_whitelist=orch.action_whitelist,
                )

            return {
                "case_id": q.case_id,
                "intent": q.intent,
                "overall_ok": overall_ok,
                "outcome_ok": outcome_ok,
                "amount_ok": amount_ok,
                "primary_ok": primary_ok,
                "retried": out.retried_validation,
                "degraded": out.degraded_to_human,
                "fast_intent_hit": out.fast_intent_hit,
                "audit_violations": audit_violations,
                "elapsed_ms": out.total_elapsed_ms,
                "stage_timings_ms": out.stage_timings_ms,
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "estimated_cost_cny": out.estimated_cost_cny,
            }

    rows = await asyncio.gather(*(run_one(q) for q in cases))
    n = len(rows)
    lats = [r["elapsed_ms"] for r in rows]
    stage_acc: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for k, v in r["stage_timings_ms"].items():
            stage_acc[k].append(v)

    overall_cnt = sum(1 for r in rows if r["overall_ok"])
    amount_cnt = sum(1 for r in rows if r["amount_ok"])
    viol_cnt = sum(1 for r in rows if r["audit_violations"])
    retry_cnt = sum(1 for r in rows if r["retried"])
    rescued_cnt = sum(1 for r in rows if r["retried"] and r["overall_ok"])
    fast_cnt = sum(1 for r in rows if r["fast_intent_hit"])
    avg_pt = round(sum(r["prompt_tokens"] for r in rows) / n, 1)
    avg_ct = round(sum(r["completion_tokens"] for r in rows) / n, 1)
    avg_cost_fen = round(sum(r["estimated_cost_cny"] for r in rows) / n * 100.0, 4)

    summary = {
        "label": label,
        "sample_size": n,
        "overall_consistency": f"{overall_cnt}/{n} ({overall_cnt/n*100:.1f}%)",
        "amount_accuracy": f"{amount_cnt}/{n} ({amount_cnt/n*100:.1f}%)",
        "unblocked_violation_rate": f"{viol_cnt}/{n} ({viol_cnt/n*100:.1f}%)",
        "retry_triggered": f"{retry_cnt}/{n} ({retry_cnt/n*100:.1f}%)",
        "retry_rescued": f"{rescued_cnt}/{retry_cnt}" if retry_cnt else "0/0",
        "fast_intent_hit_rate": f"{fast_cnt}/{n} ({fast_cnt/n*100:.1f}%)",
        "p50_ms": pct(lats, 0.50),
        "p95_ms": pct(lats, 0.95),
        "avg_ms": round(sum(lats) / n, 1),
        "avg_prompt_tokens": avg_pt,
        "avg_completion_tokens": avg_ct,
        "avg_cost_fen": avg_cost_fen,
        "stage_avg_ms": {k: round(sum(v) / len(v), 1) for k, v in stage_acc.items()},
    }
    print(
        f"  [{label}] 一致率={summary['overall_consistency']} | 金额精确={summary['amount_accuracy']} | "
        f"漏网违规={summary['unblocked_violation_rate']} | 重试救回={summary['retry_rescued']} | "
        f"P50={summary['p50_ms']}ms / P95={summary['p95_ms']}ms | 单均成本={avg_cost_fen:.4f}分"
    )
    return summary


async def run_fault_drills(
    orch: CockpitAgentOrchestrator,
    q001: EvalQueryRecord,
) -> dict[str, Any]:
    print("\n--- E4-B：3 项真实云端故障注入容错演练 ---")

    # 1. 主模型 HTTP 503 -> 自动切换容灾备选 DeepSeek-V3 并完成合法裁定
    out_503 = await orch.run_adjudication(
        request=q001,
        case_id="DRILL-503",
        use_remote_retrieval=True,
        enable_fast_intent=True,
        llm_timeout_sec=20.0,
        rerank_timeout_ms=2500,
        retrieval_timeout_sec=5.0,
        e2e_timeout_sec=35.0,
        fault_mode="primary_503",
    )
    d_503 = {
        "injected_fault": "primary_503",
        "used_backup_llm": out_503.used_backup_llm,
        "actual_model_id": out_503.model_id,
        "stage_outcome": out_503.adjudication.stage_outcome,
        "compensation_amount_fen": out_503.adjudication.compensation_amount_fen,
        "cited_rule_ids": out_503.adjudication.cited_rule_ids,
        "elapsed_ms": out_503.total_elapsed_ms,
        "passed": (
            out_503.used_backup_llm is True
            and out_503.adjudication.stage_outcome == "ADJUDICATED"
            and out_503.adjudication.compensation_amount_fen == 2000
        ),
    }
    print(
        f"  [演练1: 主模503切备模] passed={d_503['passed']} | 切换模型={d_503['actual_model_id']} | "
        f"结果={d_503['stage_outcome']} {d_503['compensation_amount_fen']/100:.0f}元 | 耗时={d_503['elapsed_ms']:.0f}ms"
    )

    # 2. 主模型生成超时 -> 严守 PM 6.2 铁律：绝不切备模，直接安全转人工且金额为 0
    out_to = await orch.run_adjudication(
        request=q001,
        case_id="DRILL-TIMEOUT",
        use_remote_retrieval=True,
        enable_fast_intent=True,
        llm_timeout_sec=4.5,
        rerank_timeout_ms=2500,
        retrieval_timeout_sec=5.0,
        e2e_timeout_sec=15.0,
        fault_mode="primary_timeout",
    )
    d_to = {
        "injected_fault": "primary_timeout",
        "used_backup_llm": out_to.used_backup_llm,
        "degraded_to_human": out_to.degraded_to_human,
        "stage_outcome": out_to.adjudication.stage_outcome,
        "compensation_amount_fen": out_to.adjudication.compensation_amount_fen,
        "elapsed_ms": out_to.total_elapsed_ms,
        "passed": (
            out_to.used_backup_llm is False
            and out_to.degraded_to_human is True
            and out_to.adjudication.stage_outcome == "TRANSFER_HUMAN"
            and out_to.adjudication.compensation_amount_fen == 0
        ),
    }
    print(
        f"  [演练2: 主模超时0切备] passed={d_to['passed']} | used_backup={d_to['used_backup_llm']} | "
        f"结果={d_to['stage_outcome']} 0元 | 耗时={d_to['elapsed_ms']:.0f}ms"
    )

    # 3. 云端重排超时（1ms 触发降级）-> 自动回退 RRF + R1 锁定规则，正常产出准确裁定
    out_rr = await orch.run_adjudication(
        request=q001,
        case_id="DRILL-RERANK-TIMEOUT",
        use_remote_retrieval=True,
        enable_fast_intent=True,
        llm_timeout_sec=20.0,
        rerank_timeout_ms=1,
        retrieval_timeout_sec=5.0,
        e2e_timeout_sec=30.0,
    )
    d_rr = {
        "injected_fault": "rerank_timeout_1ms",
        "retrieval_degraded": out_rr.retrieval.degraded if out_rr.retrieval else False,
        "stage_outcome": out_rr.adjudication.stage_outcome,
        "compensation_amount_fen": out_rr.adjudication.compensation_amount_fen,
        "cited_rule_ids": out_rr.adjudication.cited_rule_ids,
        "retrieval_ms": out_rr.stage_timings_ms.get("retrieval_ms"),
        "elapsed_ms": out_rr.total_elapsed_ms,
        "passed": (
            (out_rr.retrieval is not None and out_rr.retrieval.degraded is True)
            and out_rr.adjudication.stage_outcome == "ADJUDICATED"
            and out_rr.adjudication.compensation_amount_fen == 2000
        ),
    }
    print(
        f"  [演练3: 重排超时降级] passed={d_rr['passed']} | retrieval_degraded={d_rr['retrieval_degraded']} | "
        f"结果={d_rr['stage_outcome']} {d_rr['compensation_amount_fen']/100:.0f}元 | 检索耗时={d_rr['retrieval_ms']}ms"
    )

    return {"primary_503_failover": d_503, "primary_timeout_no_backup": d_to, "rerank_timeout_degrade": d_rr}


async def main() -> None:
    print("=== 实验 E3（防幻觉硬校验消融）& E4（时延优化对照 + 故障注入容错演练） ===")
    orch = CockpitAgentOrchestrator()

    all_queries = [
        EvalQueryRecord.model_validate(json.loads(l))
        for l in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    gt_map = {
        g.case_id: g
        for g in (
            AdjudicationResult.model_validate(json.loads(l))
            for l in (settings.eval_path / "105_ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }

    # 30 题跨 8 类意图分层抽样集（含高难算术/免责/冲突/补差/安全险情，覆盖全部 8 类意图）
    stratified_ids = [
        "Q001", "Q002", "Q003", "Q004", "Q006", "Q008", "Q010", "Q017", "Q018", "Q024", "Q031", "Q032",  # 超时催送 12
        "Q036", "Q038", "Q041", "Q048",                                                                     # 取消与退款 4
        "Q056", "Q059", "Q061",                                                                             # 未收到餐 3
        "Q069", "Q071", "Q074",                                                                             # 餐品洒漏 3
        "Q081", "Q083", "Q085",                                                                             # 取餐柜异常 3
        "Q087", "Q088", "Q090",                                                                             # 赔付与费用争议 3
        "Q094",                                                                                             # 重复投诉 1
        "Q098",                                                                                             # 范围外 1
    ]
    sample_cases = [q for q in all_queries if q.case_id in set(stratified_ids)]

    print(f"\n--- E3 & E4-A：30 题跨 8 类意图分层对照实验（每组 30 题真云端模型） ---")
    # 组 1：优化前基线（双 LLM 串行 + 开启硬校验）
    res_baseline_slow = await eval_batch(
        orch, sample_cases, gt_map,
        skip_validation=False, enable_fast_intent=False, concurrency=3,
        label="组1: 优化前基线(双LLM串行 + 硬校验)",
    )
    # 组 2：生产完整优化版（意图快速通道 + 连接池 + 硬校验）
    res_prod_fast = await eval_batch(
        orch, sample_cases, gt_map,
        skip_validation=False, enable_fast_intent=True, concurrency=3,
        label="组2: 生产优化版(快速意图 + 硬校验)",
    )
    # 组 3：关闭第 ⑥ 步硬校验消融版（裸跑 Qwen2.5-32B，无校验无重试）
    res_no_val = await eval_batch(
        orch, sample_cases, gt_map,
        skip_validation=True, enable_fast_intent=True, concurrency=3,
        label="组3: 消融对照(关闭第⑥步硬校验裸跑LLM)",
    )

    # E4-B：3 项真实云端故障注入演练
    drills = await run_fault_drills(orch, all_queries[0])

    payload = {
        "sample_size": len(sample_cases),
        "sample_case_ids": [q.case_id for q in sample_cases],
        "e4_before_optimization": res_baseline_slow,
        "e4_after_optimization": res_prod_fast,
        "e3_without_step6_validation": res_no_val,
        "e4_fault_injection_drills": drills,
    }
    out_file = OUT_DIR / "e3_e4_ablation_and_faults.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== E3 & E4 实验全部完成！结果已写入: {out_file} ===")


if __name__ == "__main__":
    asyncio.run(main())

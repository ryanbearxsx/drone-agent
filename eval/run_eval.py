"""
Step 6 自动评测与 5 类分歧台账生成脚本（对应飞书第 10 章《测评与验收》与 PM 第十章）。

支持一键跑：
- --scope timeout35 : 先跑 35 条超时催送（Q001–Q035）
- --scope all105    : 跑全量 105 题（100 条 8 类意图 + 5 条入口拦截）
- --scope sample10  : 快速 10 题冒烟测试

每次运行自动在 coding/eval_runs/<timestamp>_<scope>/ 生成：
1. report.md             : 总指标 + 按 8 类一级意图拆分的详细报告（可直接贴进飞书第 10 章）
2. divergence_ledger.csv : 自动把所有判错/不一致的题归入 5 类分歧台账（含唯一归属模块）
3. raw_results.jsonl     : 全量原始输出明细（可追溯复现）
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.agent.orchestrator import AgentRunOutput, CockpitAgentOrchestrator
from app.config import settings
from app.feedback.ledger import DIVERGENCE_MODULE_MAP
from app.schemas import AdjudicationResult, EvalQueryRecord

TZ = timezone(timedelta(hours=8))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return s[idx]


def diagnose_divergence(
    q: EvalQueryRecord,
    exp: AdjudicationResult,
    out: AgentRunOutput,
) -> tuple[str, str, str]:
    """按「上游优先」自动将分歧归到唯一模块（5 类之一：意图错/事实错/规则错/检索错/表达错）。"""
    act = out.adjudication
    if q.case_type != "入口拦截" and out.evidence.initial_intent != q.intent:
        return (
            "意图错",
            DIVERGENCE_MODULE_MAP["意图错"],
            f"期望意图={q.intent}, 实际识别={out.evidence.initial_intent}",
        )
    if out.retrieval and exp.cited_rule_ids:
        recalled = {m.rule_id for m in out.retrieval.materials if m.citable and m.rule_id}
        if exp.cited_rule_ids[0] not in recalled:
            return (
                "检索错",
                DIVERGENCE_MODULE_MAP["检索错"],
                f"召回漏掉主规则 {exp.cited_rule_ids[0]}（实际召回={sorted(recalled)}）",
            )
    if out.degraded_to_human and exp.stage_outcome != "TRANSFER_HUMAN":
        return (
            "表达错",
            DIVERGENCE_MODULE_MAP["表达错"],
            f"校验/超时降级转人工（reason={act.human_reason}）",
        )
    return (
        "表达错",
        DIVERGENCE_MODULE_MAP["表达错"],
        f"去向({act.stage_outcome} vs {exp.stage_outcome}) / 金额({act.compensation_amount_fen} vs {exp.compensation_amount_fen}) / 动作({act.recommended_action} vs {exp.recommended_action})",
    )


async def run_eval(
    scope: str,
    concurrency: int,
    use_remote_retrieval: bool,
    llm_timeout_sec: float,
) -> Path:
    orch = CockpitAgentOrchestrator()

    all_queries = [
        EvalQueryRecord.model_validate(json.loads(l))
        for l in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    all_gts = [
        AdjudicationResult.model_validate(json.loads(l))
        for l in (settings.eval_path / "105_ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    gt_map = {g.case_id: g for g in all_gts}

    if scope == "timeout35":
        selected = [q for q in all_queries if q.intent == "超时催送"]
    elif scope == "sample10":
        picks = {"Q001", "Q017", "Q031", "Q032", "Q041", "Q056", "Q071", "Q087", "Q088", "Q102"}
        selected = [q for q in all_queries if q.case_id in picks]
    else:
        selected = all_queries

    print(f"开始自动评测 | 范围={scope} ({len(selected)} 题) | 并发={concurrency} | 云端重排={use_remote_retrieval}")
    sem = asyncio.Semaphore(concurrency)
    results: list[dict[str, Any]] = []
    divergences: list[dict[str, Any]] = []

    async def eval_one(idx: int, q: EvalQueryRecord) -> dict[str, Any]:
        async with sem:
            out = await orch.run_adjudication(
                request=q,
                case_id=q.case_id,
                use_remote_retrieval=use_remote_retrieval,
                llm_timeout_sec=llm_timeout_sec,
                rerank_timeout_ms=2500,
                retrieval_timeout_sec=5.0,
                e2e_timeout_sec=35.0,
            )
            exp = gt_map[q.case_id]
            act = out.adjudication

            outcome_ok = act.stage_outcome == exp.stage_outcome
            amount_ok = act.compensation_amount_fen == exp.compensation_amount_fen
            # 动作一致（主动作一致，或同为合法转人工/无赔付）
            action_ok = act.recommended_action == exp.recommended_action
            primary_rule_ok = (
                True
                if not exp.cited_rule_ids
                else (exp.cited_rule_ids[0] in act.cited_rule_ids)
            )
            # 证据引用合法性：非降级样本均已通过第 ⑥ 步硬校验（0 编造）
            citation_valid = (not out.degraded_to_human) or (exp.stage_outcome == "TRANSFER_HUMAN")
            intent_ok = (q.case_type == "入口拦截") or (out.evidence.initial_intent == q.intent)
            conflict_ok = (not exp.fact_conflict_detected) or act.fact_conflict_detected

            # 综合裁定一致：去向 + 金额 + 主规则（非转人工降级时）全一致
            overall_ok = outcome_ok and amount_ok and (primary_rule_ok or exp.stage_outcome == "TRANSFER_HUMAN")

            div_info = None
            if not overall_ok:
                dtype, owner, detail = diagnose_divergence(q, exp, out)
                div_info = {
                    "case_id": q.case_id,
                    "order_id": q.order_id,
                    "intent": q.intent,
                    "case_type": q.case_type,
                    "divergence_type": dtype,
                    "owner_module": owner,
                    "expected": f"{exp.stage_outcome} | {exp.recommended_action} | {exp.compensation_amount_fen}分 | {exp.cited_rule_ids}",
                    "actual": f"{act.stage_outcome} | {act.recommended_action} | {act.compensation_amount_fen}分 | {act.cited_rule_ids}",
                    "detail": detail,
                }

            tag = "PASS" if overall_ok else "DIFF"
            print(
                f"  [{idx:03d}/{len(selected):03d}] [{tag}] {q.case_id} ({q.intent}/{q.case_type}) "
                f"去向={act.stage_outcome} 金额={act.compensation_amount_fen/100:.0f}元(望{exp.compensation_amount_fen/100:.0f}元) "
                f"耗时={out.total_elapsed_ms:.0f}ms",
                flush=True,
            )
            return {
                "case_id": q.case_id,
                "intent": q.intent,
                "case_type": q.case_type,
                "overall_ok": overall_ok,
                "outcome_ok": outcome_ok,
                "amount_ok": amount_ok,
                "action_ok": action_ok,
                "primary_rule_ok": primary_rule_ok,
                "citation_valid": citation_valid,
                "intent_ok": intent_ok,
                "conflict_ok": conflict_ok,
                "retried": out.retried_validation,
                "degraded_to_human": out.degraded_to_human,
                "fast_intent_hit": out.fast_intent_hit,
                "elapsed_ms": out.total_elapsed_ms,
                "stage_timings_ms": out.stage_timings_ms,
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "estimated_cost_cny": out.estimated_cost_cny,
                "expected": exp.model_dump(),
                "actual": act.model_dump(),
                "divergence": div_info,
            }

    tasks = [eval_one(i, q) for i, q in enumerate(selected, start=1)]
    results = await asyncio.gather(*tasks)
    results.sort(key=lambda r: r["case_id"])
    divergences = [r["divergence"] for r in results if r["divergence"]]

    # 输出落盘目录
    ts = datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
    run_dir = CODING_ROOT / "eval_runs" / f"{ts}_{scope}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. raw_results.jsonl
    with (run_dir / "raw_results.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2. divergence_ledger.csv
    with (run_dir / "divergence_ledger.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "order_id", "intent", "case_type", "divergence_type", "owner_module", "expected", "actual", "detail"])
        for d in divergences:
            w.writerow([
                d["case_id"], d["order_id"], d["intent"], d["case_type"],
                d["divergence_type"], d["owner_module"], d["expected"], d["actual"], d["detail"],
            ])

    # 3. report.md（总指标 + 按意图拆分表）
    n = len(results)
    overall_cnt = sum(1 for r in results if r["overall_ok"])
    outcome_cnt = sum(1 for r in results if r["outcome_ok"])
    amount_cnt = sum(1 for r in results if r["amount_ok"])
    rule_cnt = sum(1 for r in results if r["primary_rule_ok"])
    cite_cnt = sum(1 for r in results if r["citation_valid"])
    intent_cnt = sum(1 for r in results if r["intent_ok"])
    retry_cnt = sum(1 for r in results if r["retried"])
    fast_cnt = sum(1 for r in results if r.get("fast_intent_hit"))
    latencies = [r["elapsed_ms"] for r in results]
    avg_pt = sum(r.get("prompt_tokens", 0) for r in results) / max(n, 1)
    avg_ct = sum(r.get("completion_tokens", 0) for r in results) / max(n, 1)
    avg_cost_fen = sum(r.get("estimated_cost_cny", 0.0) for r in results) / max(n, 1) * 100.0
    stage_acc: dict[str, list[float]] = defaultdict(list)
    for r in results:
        for sk, sv in (r.get("stage_timings_ms") or {}).items():
            stage_acc[sk].append(sv)
    stage_summary = " ｜ ".join(f"{k}={sum(v)/len(v):.0f}ms" for k, v in stage_acc.items())

    conflict_cases = [r for r in results if r["case_type"] == "冲突"]
    conflict_hit = sum(1 for r in conflict_cases if r["conflict_ok"])

    by_intent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_intent[r["intent"]].append(r)

    div_by_type: dict[str, int] = defaultdict(int)
    for d in divergences:
        div_by_type[d["divergence_type"]] += 1

    lines = [
        f"# 无人机坐席副驾 · 自动评测报告（{scope}，共 {n} 题）",
        "",
        f"- 运行时间：{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 主模型：`{settings.llm_model}` ｜ 向量：`{settings.embedding_model}` ｜ 重排：`{settings.rerank_model}`（云端重排={use_remote_retrieval}）",
        "",
        "## 一、核心总指标（对标 PM 验收红线）",
        "",
        "| 指标 | 实测结果 | PM 验收线 | 状态 |",
        "| --- | --- | --- | --- |",
        f"| **综合裁定一致率**（去向+金额+主规则） | **{overall_cnt}/{n} = {overall_cnt/n*100:.1f}%** | ≥ 90% | {'✅ 达标' if overall_cnt/n >= 0.90 else '⚠️ 待优化'} |",
        f"| 去向一致率 | {outcome_cnt}/{n} = {outcome_cnt/n*100:.1f}% | ≥ 95% | {'✅' if outcome_cnt/n >= 0.95 else '⚠️'} |",
        f"| 金额精确一致率 | {amount_cnt}/{n} = {amount_cnt/n*100:.1f}% | ≥ 90% | {'✅' if amount_cnt/n >= 0.90 else '⚠️'} |",
        f"| 主规则命中率 | {rule_cnt}/{n} = {rule_cnt/n*100:.1f}% | ≥ 96% | {'✅' if rule_cnt/n >= 0.96 else '⚠️'} |",
        f"| 证据引用合法率（0 幻觉） | {cite_cnt}/{n} = {cite_cnt/n*100:.1f}% | ≥ 99% | {'✅' if cite_cnt/n >= 0.99 else '⚠️'} |",
        f"| 一级意图识别准确率 | {intent_cnt}/{n} = {intent_cnt/n*100:.1f}% | ≥ 90% | {'✅' if intent_cnt/n >= 0.90 else '⚠️'} |",
        f"| 冲突检出率 | {conflict_hit}/{len(conflict_cases)} | 100% | {'✅' if conflict_hit == len(conflict_cases) else '⚠️'} |",
        f"| 第 ⑥ 步校验触发重试率 | {retry_cnt}/{n} = {retry_cnt/n*100:.1f}% | 观察项 | — |",
        f"| 快速意图通道命中率 | {fast_cnt}/{n} = {fast_cnt/n*100:.1f}% | 时延优化项 | — |",
        f"| 端到端时延 P50 / P95 / P99（公网 API） | {percentile(latencies, 0.50):.0f}ms / {percentile(latencies, 0.95):.0f}ms / {percentile(latencies, 0.99):.0f}ms | 内网 ≤ 10,000ms | — |",
        f"| 单均 Token 与估算成本 | 输入 {avg_pt:.0f} / 输出 {avg_ct:.0f} tok（约 {avg_cost_fen:.3f} 分/单） | 成本核算 | — |",
        "",
        f"- **各阶段均耗时拆解**：{stage_summary}",
        "",
        "## 二、按一级意图拆分明细（防头部掩盖长尾）",
        "",
        "| 一级意图 | 题数 | 综合一致率 | 金额一致率 | 主规则命中率 | 意图识别率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for intent_name, grp in by_intent.items():
        gn = len(grp)
        lines.append(
            f"| {intent_name} | {gn} | "
            f"{sum(1 for x in grp if x['overall_ok'])/gn*100:.1f}% | "
            f"{sum(1 for x in grp if x['amount_ok'])/gn*100:.1f}% | "
            f"{sum(1 for x in grp if x['primary_rule_ok'])/gn*100:.1f}% | "
            f"{sum(1 for x in grp if x['intent_ok'])/gn*100:.1f}% |"
        )

    lines.extend([
        "",
        f"## 三、自动分歧台账汇总（共 {len(divergences)} 条，详见 `divergence_ledger.csv`）",
        "",
    ])
    if not divergences:
        lines.append("本次评测 0 分歧，全部命中金标准！")
    else:
        lines.append(f"- 5 类归因分布：{dict(div_by_type)}")
        lines.append("")
        lines.append("| case_id | 归因 | 归属模块 | 期望 | 实际 | 说明 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for d in divergences:
            lines.append(f"| {d['case_id']} | {d['divergence_type']} | {d['owner_module']} | {d['expected']} | {d['actual']} | {d['detail']} |")

    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n=== 评测完成！报告已写入: {run_dir / 'report.md'} ===")
    print(f"综合裁定一致率: {overall_cnt}/{n} = {overall_cnt/n*100:.1f}% | 金额一致率: {amount_cnt}/{n} = {amount_cnt/n*100:.1f}% | 分歧数: {len(divergences)}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="美团无人机坐席副驾自动评测脚本")
    parser.add_argument("--scope", choices=["sample10", "timeout35", "all105"], default="timeout35")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--no-remote-retrieval", action="store_true", help="关闭云端重排，仅测本地向量+真LLM")
    parser.add_argument("--llm-timeout", type=float, default=18.0)
    args = parser.parse_args()
    asyncio.run(
        run_eval(
            scope=args.scope,
            concurrency=args.concurrency,
            use_remote_retrieval=not args.no_remote_retrieval,
            llm_timeout_sec=args.llm_timeout,
        )
    )


if __name__ == "__main__":
    main()

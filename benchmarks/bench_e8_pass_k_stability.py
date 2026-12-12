"""
实验 E8：Agent 一致性基准评测（Pass@1 / Pass@3 / Pass^3，τ-bench 口径）。

从 105 题中按 8 类一级意图 + 冲突/补差/转人工边界分层抽取 15 条代表性工单，
在生产配置（temperature=0.1）下对每道题独立运行 k=3 轮完整链路（共 45 次真模型在线裁定），实测：
1. Pass@1（单次独立通过率）；
2. Pass@3（3 次中至少 1 次通过率）；
3. Pass^3（3 次连续全部命中金标准率 —— 衡量涉资客服核心稳定性）；
4. 金额零漂移率（3 次产出赔付金额完全一致的工单占比）、主动作一致率与主规则一致率。
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.agent.orchestrator import CockpitAgentOrchestrator
from app.config import settings
from app.schemas import AdjudicationResult, EvalQueryRecord

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STRATIFIED_15 = [
    "Q001",  # 超时催送（正常）
    "Q004",  # 超时催送（冲突：不可抗力空管停飞）
    "Q006",  # 超时催送（信号不足转人工）
    "Q008",  # 超时催送（30min 70% 进位易算错边界）
    "Q018",  # 超时催送（通知通道延迟 5 元券 + 事实反推）
    "Q031",  # 超时催送 -> 事实反推取餐柜异常
    "Q036",  # 取消与退款（平台原因全额退）
    "Q041",  # 取消与退款（冲突）
    "Q056",  # 未收到餐（空格丢餐全退+5元券）
    "Q061",  # 未收到餐 -> 事实反推取餐柜异常
    "Q069",  # 餐品洒漏（严重洒漏全退）
    "Q081",  # 取餐柜异常（锁控卡死）
    "Q088",  # 赔付与费用争议（超时漏赔补差）
    "Q094",  # 重复投诉与催办
    "Q098",  # 其他 / 无法归类（噪音范围外转人工）
]


def _is_pass(act: AdjudicationResult, exp: AdjudicationResult) -> bool:
    outcome_ok = act.stage_outcome == exp.stage_outcome
    amount_ok = act.compensation_amount_fen == exp.compensation_amount_fen
    primary_rule_ok = True if not exp.cited_rule_ids else (exp.cited_rule_ids[0] in act.cited_rule_ids)
    return bool(outcome_ok and amount_ok and (primary_rule_ok or exp.stage_outcome == "TRANSFER_HUMAN"))


async def main() -> None:
    orch = CockpitAgentOrchestrator()
    q_map = {
        q.case_id: q
        for q in (
            EvalQueryRecord.model_validate(json.loads(line))
            for line in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    gt_map = {
        g.case_id: g
        for g in (
            AdjudicationResult.model_validate(json.loads(line))
            for line in (settings.eval_path / "105_ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    k = 3
    sem = asyncio.Semaphore(3)
    print(f"=== 实验 E8：Agent 稳定性基准 Pass@k / Pass^k（15 题 × {k} 轮 = {len(STRATIFIED_15)*k} 次真模型裁定） ===")

    async def run_trial(cid: str, trial_idx: int) -> dict[str, Any]:
        async with sem:
            out = await orch.run_adjudication(
                request=q_map[cid],
                case_id=cid,
                use_remote_retrieval=True,
                llm_timeout_sec=25.0,
                rerank_timeout_ms=2500,
                retrieval_timeout_sec=5.0,
                e2e_timeout_sec=35.0,
            )
            act = out.adjudication
            exp = gt_map[cid]
            ok = _is_pass(act, exp)
            return {
                "case_id": cid,
                "trial": trial_idx,
                "pass": ok,
                "stage_outcome": act.stage_outcome,
                "amount_fen": act.compensation_amount_fen,
                "recommended_action": act.recommended_action,
                "primary_rule": act.cited_rule_ids[0] if act.cited_rule_ids else "",
                "retried": out.retried_validation,
                "elapsed_ms": out.total_elapsed_ms,
            }

    tasks = [run_trial(cid, t) for cid in STRATIFIED_15 for t in range(1, k + 1)]
    raw_trials = await asyncio.gather(*tasks)

    by_case: dict[str, list[dict[str, Any]]] = {cid: [] for cid in STRATIFIED_15}
    for tr in raw_trials:
        by_case[tr["case_id"]].append(tr)

    case_summaries: list[dict[str, Any]] = []
    pass_at_1_vals: list[float] = []
    pass_at_k_cnt = 0
    pass_pow_k_cnt = 0
    zero_drift_cnt = 0
    action_cons_cnt = 0
    rule_cons_cnt = 0

    for cid in STRATIFIED_15:
        runs = sorted(by_case[cid], key=lambda x: x["trial"])
        c = sum(1 for r in runs if r["pass"])
        amounts = [r["amount_fen"] for r in runs]
        actions = [r["recommended_action"] for r in runs]
        rules = [r["primary_rule"] for r in runs]

        p1 = round(c / k, 4)
        at_k = c >= 1
        pow_k = c == k
        amt_stable = len(set(amounts)) == 1
        act_stable = len(set(actions)) == 1
        rule_stable = len(set(rules)) == 1

        pass_at_1_vals.append(p1)
        pass_at_k_cnt += int(at_k)
        pass_pow_k_cnt += int(pow_k)
        zero_drift_cnt += int(amt_stable)
        action_cons_cnt += int(act_stable)
        rule_cons_cnt += int(rule_stable)

        case_summaries.append({
            "case_id": cid,
            "intent": q_map[cid].intent,
            "pass_count": c,
            "pass_at_1": p1,
            "pass_at_3": at_k,
            "pass_pow_3": pow_k,
            "amount_zero_drift": amt_stable,
            "action_consistent": act_stable,
            "amounts_fen": amounts,
            "actions": actions,
            "primary_rules": rules,
        })
        print(
            f"  {cid} ({q_map[cid].intent:8s}) | 通过={c}/{k} | Pass^3={str(pow_k):5s} | "
            f"金额={amounts} (零漂移={amt_stable}) | 动作一致={act_stable}"
        )

    n = len(STRATIFIED_15)
    summary = {
        "k": k,
        "sample_size": n,
        "total_trials": n * k,
        "temperature": settings.llm_temperature,
        "pass_at_1": round(sum(pass_at_1_vals) / n, 4),
        "pass_at_3": round(pass_at_k_cnt / n, 4),
        "pass_pow_3": round(pass_pow_k_cnt / n, 4),
        "amount_zero_drift_rate": round(zero_drift_cnt / n, 4),
        "action_consistency_rate": round(action_cons_cnt / n, 4),
        "primary_rule_consistency_rate": round(rule_cons_cnt / n, 4),
        "cases": case_summaries,
    }

    out_path = OUT_DIR / "e8_pass_k_stability.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== E8 汇总 ({out_path}) ===")
    print(
        f"Pass@1={summary['pass_at_1']*100:.1f}% | Pass@3={summary['pass_at_3']*100:.1f}% | "
        f"Pass^3={summary['pass_pow_3']*100:.1f}% ({pass_pow_k_cnt}/{n}) | "
        f"金额零漂移率={summary['amount_zero_drift_rate']*100:.1f}% | "
        f"主动作一致率={summary['action_consistency_rate']*100:.1f}%"
    )


if __name__ == "__main__":
    asyncio.run(main())

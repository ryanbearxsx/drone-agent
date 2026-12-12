"""
实验 E9：全量 105 题过程轨迹合规率、冲突检测精确/召回/F1 与坐席转人工（Escalation）漏转/误转平衡评测（0 LLM 额外费用）。

基于已产出的全量 105 题真模型实测明细（coding/eval_runs/20261206_153239_all105/raw_results.jsonl）
以及三层并发取证工具真实轨迹回放，统计大厂生产级 Agent 必看的 3 组过程与风控指标：
1. 工具调用轨迹指标（105 题）：
   - 入口拦截 0 下游工具泄漏率（Q101–Q105）；
   - 单单工具调用步数分布（min / mean / P95 / max）与 <=7 次红线合规率；
   - Tier-1 / Tier-2 工具执行成功率与超时率为 0 验证。
2. 冲突检测混淆矩阵（100 题有效订单）：
   - Precision / Recall / F1 / 正常单误报率（FPR）。
3. 坐席副驾转人工权衡矩阵（Escalation Trade-off，100 题有效订单）：
   - 危险漏转率（Missed Escalation：该转人工却出了赔付结论）vs 过度误转率（Over-Escalation：本可自动裁定却转了人工）；
   - Escalation Precision / Recall / F1 及全量明细 case_id。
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

from app.config import settings
from app.schemas import EvalQueryRecord
from app.tools.mock_fulfillment import MockFulfillmentService

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_EVAL_PATH = CODING_ROOT / "eval_runs" / "20261206_153239_all105" / "raw_results.jsonl"


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 2)


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


async def audit_tool_trajectories() -> dict[str, Any]:
    svc = MockFulfillmentService()
    queries = [
        EvalQueryRecord.model_validate(json.loads(line))
        for line in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    entry_cases = 0
    entry_zero_leak = 0
    non_entry_calls: list[int] = []
    tier1_calls = 0
    tier2_calls = 0
    budget_ok = 0
    tool_errors = 0

    for q in queries:
        entry = svc.check_entry(q)
        if not (entry.order_exists and entry.is_drone_order):
            entry_cases += 1
            ev = await svc.gather_evidence(q, initial_intent="入口拦截", case_id=q.case_id)
            if ev.total_tool_calls == 0:
                entry_zero_leak += 1
            continue

        ev = await svc.gather_evidence(q, initial_intent=q.intent, case_id=q.case_id)
        non_entry_calls.append(ev.total_tool_calls)
        if ev.total_tool_calls <= 7:
            budget_ok += 1
        for tr in ev.tool_traces:
            if tr.tier == 1:
                tier1_calls += 1
            elif tr.tier == 2:
                tier2_calls += 1
            if tr.timed_out or tr.error:
                tool_errors += 1

    total_non_entry = len(non_entry_calls)
    return {
        "total_cases": len(queries),
        "entry_gate_cases": entry_cases,
        "entry_gate_zero_tool_leakage_rate": _safe_div(entry_zero_leak, entry_cases),
        "non_entry_cases": total_non_entry,
        "tool_calls_min": min(non_entry_calls) if non_entry_calls else 0,
        "tool_calls_mean": round(sum(non_entry_calls) / total_non_entry, 2) if total_non_entry else 0.0,
        "tool_calls_p95": pct([float(x) for x in non_entry_calls], 0.95),
        "tool_calls_max": max(non_entry_calls) if non_entry_calls else 0,
        "within_7_call_budget_rate": _safe_div(budget_ok, total_non_entry),
        "tier1_total_calls": tier1_calls,
        "tier2_followup_total_calls": tier2_calls,
        "tool_error_or_timeout_count": tool_errors,
    }


def evaluate_confusion_matrices() -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in RAW_EVAL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    non_entry = [r for r in rows if r["case_type"] != "入口拦截"]

    # 1. 冲突检测混淆矩阵
    c_tp = c_fp = c_fn = c_tn = 0
    c_fp_ids: list[str] = []
    c_fn_ids: list[str] = []
    for r in non_entry:
        exp_c = bool(r["expected"]["fact_conflict_detected"])
        act_c = bool(r["actual"]["fact_conflict_detected"])
        if exp_c and act_c:
            c_tp += 1
        elif (not exp_c) and act_c:
            c_fp += 1
            c_fp_ids.append(r["case_id"])
        elif exp_c and (not act_c):
            c_fn += 1
            c_fn_ids.append(r["case_id"])
        else:
            c_tn += 1

    c_prec = _safe_div(c_tp, c_tp + c_fp)
    c_rec = _safe_div(c_tp, c_tp + c_fn)
    c_f1 = _safe_div(2 * c_prec * c_rec, c_prec + c_rec)
    c_fpr = _safe_div(c_fp, c_fp + c_tn)

    # 2. 转人工（TRANSFER_HUMAN）权衡矩阵
    e_tp = e_fp = e_fn = e_tn = 0
    over_escalation_ids: list[str] = []
    missed_escalation_ids: list[str] = []
    for r in non_entry:
        exp_esc = r["expected"]["stage_outcome"] == "TRANSFER_HUMAN"
        act_esc = r["actual"]["stage_outcome"] == "TRANSFER_HUMAN"
        if exp_esc and act_esc:
            e_tp += 1
        elif (not exp_esc) and act_esc:
            e_fp += 1
            over_escalation_ids.append(r["case_id"])
        elif exp_esc and (not act_esc):
            e_fn += 1
            missed_escalation_ids.append(r["case_id"])
        else:
            e_tn += 1

    e_prec = _safe_div(e_tp, e_tp + e_fp)
    e_rec = _safe_div(e_tp, e_tp + e_fn)
    e_f1 = _safe_div(2 * e_prec * e_rec, e_prec + e_rec)
    missed_rate = _safe_div(e_fn, e_tp + e_fn)
    over_rate = _safe_div(e_fp, e_fp + e_tn)

    return {
        "eval_source": str(RAW_EVAL_PATH.relative_to(CODING_ROOT)),
        "non_entry_cases": len(non_entry),
        "conflict_detection": {
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "tn": c_tn,
            "precision": c_prec,
            "recall": c_rec,
            "f1": c_f1,
            "false_positive_rate_fpr": c_fpr,
            "fp_case_ids": c_fp_ids,
            "fn_case_ids": c_fn_ids,
        },
        "escalation_tradeoff": {
            "tp_true_human": e_tp,
            "fp_over_escalation": e_fp,
            "fn_missed_escalation": e_fn,
            "tn_auto_adjudicated": e_tn,
            "precision": e_prec,
            "recall": e_rec,
            "f1": e_f1,
            "missed_escalation_rate": missed_rate,
            "over_escalation_rate": over_rate,
            "over_escalation_case_ids": over_escalation_ids,
            "missed_escalation_case_ids": missed_escalation_ids,
        },
    }


async def main() -> None:
    print("=== 实验 E9：全量 105 题过程轨迹合规率 + 冲突 F1 + 转人工漏转/误转评估 ===")
    traj = await audit_tool_trajectories()
    mats = evaluate_confusion_matrices()
    summary = {
        "tool_trajectory": traj,
        **mats,
    }
    out_path = OUT_DIR / "e9_trajectory_and_risk.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    cd = mats["conflict_detection"]
    es = mats["escalation_tradeoff"]
    print(
        f"[工具轨迹] 入口拦截零泄漏={traj['entry_gate_zero_tool_leakage_rate']*100:.1f}% ({traj['entry_gate_cases']}题) | "
        f"调用步数 min={traj['tool_calls_min']} mean={traj['tool_calls_mean']} max={traj['tool_calls_max']} | "
        f"<=7次预算合规={traj['within_7_call_budget_rate']*100:.1f}%"
    )
    print(
        f"[冲突检测] TP={cd['tp']} FP={cd['fp']} FN={cd['fn']} TN={cd['tn']} | "
        f"Precision={cd['precision']*100:.1f}% Recall={cd['recall']*100:.1f}% F1={cd['f1']*100:.1f}% FPR={cd['false_positive_rate_fpr']*100:.1f}% "
        f"(FP={cd['fp_case_ids']})"
    )
    print(
        f"[转人工权衡] TP={es['tp_true_human']} FP(过度误转)={es['fp_over_escalation']} FN(危险漏转)={es['fn_missed_escalation']} TN={es['tn_auto_adjudicated']} | "
        f"Precision={es['precision']*100:.1f}% Recall={es['recall']*100:.1f}% F1={es['f1']*100:.1f}% "
        f"(误转={es['over_escalation_case_ids']}, 漏转={es['missed_escalation_case_ids']})"
    )
    print(f"结果已写入: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())

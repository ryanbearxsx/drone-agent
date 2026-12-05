"""
Step 5 验收测试：
1. 连真硅基流动 Qwen/Qwen2.5-32B-Instruct 跑 6 道覆盖全场景的代表题：
   Q001（超时20分算钱）、Q032（深圳暴雨10元券）、Q031（冲突纠偏柜机断电）、
   Q087（柜机冒烟安全升级）、Q088（超时漏赔补差19元）、Q102（普通骑手单入口拦截）；
2. 幻觉拦截 + 带报错重试修复 + 二次失败降级转人工测试（用 mock_llm_responses 精确注入编造编号与算错钱）；
3. 主模型超时不切容灾直接转人工测试（llm_timeout_sec=0.02s）；
4. B-⑧ 坐席修改超上限二次复核拦截 + B-⑨ 重复点击幂等拦截（duplicate_blocked=True）+ 5 类分歧台账落库。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.agent.orchestrator import CockpitAgentOrchestrator
from app.config import settings
from app.feedback.ledger import DIVERGENCE_MODULE_MAP, FeedbackLedgerStore
from app.schemas import AdjudicationResult, DivergenceRecord, EvalQueryRecord, SeatConfirmRequest


async def main() -> None:
    orch = CockpitAgentOrchestrator()

    queries = [
        EvalQueryRecord.model_validate(json.loads(l))
        for l in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    gts = [
        AdjudicationResult.model_validate(json.loads(l))
        for l in (settings.eval_path / "105_ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    q_map = {q.case_id: q for q in queries}
    gt_map = {g.case_id: g for g in gts}

    # --- 1. 6 道全场景代表题连真实 Qwen2.5-32B-Instruct 实测 ---
    print("=== 1. 6 道代表题端到端实测（真实 Qwen2.5-32B-Instruct + BGE-M3 + bge-reranker-v2-m3）===")
    sample_ids = ["Q001", "Q032", "Q031", "Q087", "Q088", "Q102"]
    live_outputs = {}
    for cid in sample_ids:
        out = await orch.run_adjudication(
            request=q_map[cid],
            case_id=cid,
            use_remote_retrieval=True,
            llm_timeout_sec=15.0,
            rerank_timeout_ms=2500,
            retrieval_timeout_sec=5.0,
            e2e_timeout_sec=30.0,
        )
        live_outputs[cid] = out
        adj = out.adjudication
        exp = gt_map[cid]

        assert adj.stage_outcome == exp.stage_outcome, f"{cid} 去向不符: got {adj.stage_outcome}, exp {exp.stage_outcome}"
        assert adj.compensation_amount_fen == exp.compensation_amount_fen, (
            f"{cid} 金额不符: got {adj.compensation_amount_fen}, exp {exp.compensation_amount_fen}"
        )
        if exp.cited_rule_ids:
            assert exp.cited_rule_ids[0] in adj.cited_rule_ids, (
                f"{cid} 主规则未命中: got {adj.cited_rule_ids}, exp {exp.cited_rule_ids}"
            )
        print(
            f"  [PASS] {cid} | 去向={adj.stage_outcome} | 动作={adj.recommended_action} | "
            f"金额={adj.compensation_amount_fen/100:.0f}元 | 规则={adj.cited_rule_ids} | "
            f"重试={out.retried_validation} | 模型={out.model_id or '入口拦截'} | 总耗时={out.total_elapsed_ms:.0f}ms"
        )

    # --- 2. 第 ⑥ 步幻觉拦截 + 算错钱自动重试修复测试 ---
    print("\n=== 2. 第 ⑥ 步幻觉/算错硬拦截与重试修复测试 ===")
    bad_hallucination = {
        "stage_outcome": "ADJUDICATED",
        "intent": "超时催送",
        "secondary_intents": [],
        "fact_conflict_detected": False,
        "conflict_summary": "",
        "liability": "平台/运力责任",
        "decision_summary": "编造不存在的规则编号且心算错成19元",
        "recommended_action": "ACT-COUPON-NO-THRESHOLD",
        "secondary_actions": [],
        "refund_amount_fen": 0,
        "coupon_amount_fen": 1900,       # 故意算错（应为 2000）
        "compensation_amount_fen": 1900,
        "cited_rule_ids": ["COMP-FAKE-999"],  # 故意编造幻觉编号
        "cited_sop_ids": [],
        "cited_event_ids": ["EV-FAKE-01"],    # 故意编造事件编号
        "needs_human": False,
        "human_reason": "",
    }
    good_fixed = gt_map["Q001"].model_dump()
    out_retry = await orch.run_adjudication(
        request=q_map["Q001"],
        case_id="Q001",
        override_intent="超时催送",
        use_remote_retrieval=False,
        mock_llm_responses=[bad_hallucination, good_fixed],
    )
    assert out_retry.retried_validation is True
    assert len(out_retry.validation_errors_history) == 1
    assert out_retry.adjudication.compensation_amount_fen == 2000
    print(f"  [PASS] 首次幻觉被成功拦截（报错 {len(out_retry.validation_errors_history[0])} 条），重试 1 次后自动修复通过！")

    # 连续两次都幻觉 -> 必须强制降级转人工（金额 0）
    out_fail = await orch.run_adjudication(
        request=q_map["Q001"],
        case_id="Q001",
        override_intent="超时催送",
        use_remote_retrieval=False,
        mock_llm_responses=[bad_hallucination, bad_hallucination],
    )
    assert out_fail.degraded_to_human is True
    assert out_fail.adjudication.stage_outcome == "TRANSFER_HUMAN"
    assert out_fail.adjudication.compensation_amount_fen == 0
    print("  [PASS] 重试仍幻觉 -> 强制降级 TRANSFER_HUMAN（0 元），绝不把错误放给坐席！")

    # --- 3. 主模型生成超时不切容灾直接转人工测试 ---
    print("\n=== 3. 主模型生成超时熔断（不切容灾直接转人工）测试 ===")
    out_to = await orch.run_adjudication(
        request=q_map["Q001"],
        case_id="Q001",
        override_intent="超时催送",
        use_remote_retrieval=False,
        llm_timeout_sec=0.01,
    )
    assert out_to.degraded_to_human is True
    assert out_to.used_backup_llm is False, "生成超时严禁切换容灾模型！"
    assert out_to.adjudication.stage_outcome == "TRANSFER_HUMAN"
    print("  [PASS] 生成超时不切容灾、直接降级转人工验证通过！")

    # --- 4. B-⑧ 坐席确认二次复核 + B-⑨ 幂等防重 + 阶段 C 5 类分歧台账 ---
    print("\n=== 4. 坐席确认二次复核 + 幂等防重 + 分歧台账测试 ===")
    test_db = CODING_ROOT / "data" / "test_step5_ledger.db"
    if test_db.exists():
        test_db.unlink()
    ledger = FeedbackLedgerStore(db_path=test_db)
    adj_q1 = live_outputs["Q001"].adjudication

    # 4a. 坐席修改超动作上限 -> 必须被执行前参数复核拦截
    try:
        bad_mod = SeatConfirmRequest(
            case_id="Q001",
            order_id=adj_q1.order_id,
            decision="MODIFY",
            reason="想多补点",
            modified_action="ACT-REISSUE-COUPON",  # 上限 10000 分
            modified_coupon_fen=15000,             # 15000 > 10000 应拦截
        )
        ledger.confirm_and_execute(bad_mod, adj_q1, orch.action_whitelist, dry_run=True)
        raise AssertionError("坐席修改超动作上限未被拦截！")
    except ValueError:
        print("  [PASS] 坐席修改超动作上限被执行前二次复核成功拦截！")

    # 4b. 正常采纳 + 重复提交幂等防重
    acc = SeatConfirmRequest(case_id="Q001", order_id=adj_q1.order_id, decision="ACCEPT", adjudication_version=1)
    r1 = ledger.confirm_and_execute(acc, adj_q1, orch.action_whitelist, dry_run=True)
    r2 = ledger.confirm_and_execute(acc, adj_q1, orch.action_whitelist, dry_run=True)
    assert r1.accepted is True and r1.duplicate_blocked is False
    assert r2.duplicate_blocked is True
    print(f"  [PASS] 首次执行成功，重复点击命中幂等键 {r2.idempotency_key} 被成功拦截（不重复发券）！")

    # 4c. 写入 5 类分歧台账
    ledger.record_divergence(
        DivergenceRecord(
            case_id="Q001",
            order_id=adj_q1.order_id,
            expected_summary="20元无门槛券",
            actual_summary="19元无门槛券（模拟演练）",
            divergence_type="表达错",
            owner_module=DIVERGENCE_MODULE_MAP["表达错"],
            recorder="SEAT-001",
        )
    )
    assert len(ledger.list_divergences()) == 1
    test_db.unlink()
    print("  [PASS] 5 类分歧台账写入与查询验证通过！")

    print("\n=== Step 5 全部验收通过！===")


if __name__ == "__main__":
    asyncio.run(main())

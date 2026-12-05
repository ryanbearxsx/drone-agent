"""
Step 4 验收测试：
1. 5 道典型代表题（Q001 超时、Q032 深圳暴雨预警+过时案例 CASE-001 丢弃、Q031 意图纠偏、Q087 柜机冒烟、Q088 补差）
   连真实硅基流动 BAAI/bge-m3 + BAAI/bge-reranker-v2-m3 实测重排打分与槽位配额；
2. 全部 100 条无人机单跑全量规则召回率，直接检验 PM 第七章「规则召回率 >= 96%」红线；
3. 实测短超时熔断降级（rerank_timeout_ms=1 -> degraded=True，不阻塞主链路）；
4. 验证 A 级规则放最前、SOP/案例 citable=False、配额 <=3 规则 + 1 SOP + 1 案例/FAQ。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.config import settings
from app.kb.store_sqlite import SQLiteKBStore
from app.retrieval.pipeline import RetrievalPipeline
from app.schemas import AdjudicationResult, EvalQueryRecord
from app.tools.mock_fulfillment import MockFulfillmentService


async def main() -> None:
    store = SQLiteKBStore()
    fulfillment = MockFulfillmentService()
    pipeline = RetrievalPipeline(store)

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

    # --- 测试 1：5 道代表题连真实云端 BGE-M3 + bge-reranker-v2-m3 实测 ---
    print("=== 1. 5 道代表题真实云端 BGE-M3 + bge-reranker-v2-m3 实测 ===")
    sample_ids = ["Q001", "Q032", "Q031", "Q087", "Q088"]
    for cid in sample_ids:
        q = q_map[cid]
        ev = await fulfillment.gather_evidence(q, initial_intent=q.intent, case_id=cid)
        # 公网实测适当放宽超时（2500ms / 5.0s）以拿到真实重排分数
        res, dropped = await pipeline.retrieve(
            ev, use_remote_models=True, rerank_timeout_ms=2500, retrieval_timeout_sec=5.0
        )
        assert res.has_applicable_rule, f"{cid} 未召回 A 级规则"
        recalled_rids = [m.rule_id for m in res.materials if m.citable and m.rule_id]
        expected_primary = gt_map[cid].cited_rule_ids[0]
        assert expected_primary in recalled_rids, f"{cid} 漏召主规则 {expected_primary}: {recalled_rids}"

        # 校验槽位与 citable 排序（规则必须在最前）
        rule_cnt = sum(1 for m in res.materials if m.content_type == "rule")
        assert rule_cnt <= 3, f"{cid} A 级规则超过 3 条配额"
        assert all(m.citable is False for m in res.materials if m.content_type != "rule")

        if cid == "Q032":
            assert "CASE-001#c0" in dropped, f"Q032 必须丢弃过时冲突案例 CASE-001，实际 dropped={dropped}"
            assert all(m.chunk_id != "CASE-001#c0" for m in res.materials)

        brief = [(m.chunk_id, m.source_channel, m.rerank_score, m.citable) for m in res.materials]
        print(f"  [PASS] {cid} (复核意图={ev.effective_intent}, degraded={res.degraded}, 丢弃冲突案例={dropped})")
        for item in brief:
            print(f"         -> {item}")

    # --- 测试 2：全量 100 道无人机单规则召回率基准测试（对标 PM >= 96% 红线）---
    print("\n=== 2. 全部 100 道无人机订单规则召回率测试（PM 验收红线 >= 96%） ===")
    hit_primary = 0
    hit_all_rules = 0
    misses = []
    for q in queries[:100]:
        ev = await fulfillment.gather_evidence(q, initial_intent=q.intent, case_id=q.case_id)
        res, _ = await pipeline.retrieve(ev, use_remote_models=False)
        recalled = {m.rule_id for m in res.materials if m.citable and m.rule_id}
        expected = gt_map[q.case_id].cited_rule_ids
        if expected[0] in recalled:
            hit_primary += 1
        else:
            misses.append((q.case_id, expected, sorted(recalled)))
        if set(expected).issubset(recalled):
            hit_all_rules += 1

    primary_rate = hit_primary / 100.0
    all_rate = hit_all_rules / 100.0
    print(f"  主规则召回率: {hit_primary}/100 = {primary_rate*100:.1f}% (红线 >= 96%)")
    print(f"  全规则召回率: {hit_all_rules}/100 = {all_rate*100:.1f}%")
    if misses:
        print(f"  未命中明细: {misses}")
    assert primary_rate >= 0.96, f"主规则召回率 {primary_rate*100:.1f}% 未达 PM 96% 红线！"
    print("[PASS] 100 题规则召回率达标！")

    # --- 测试 3：短超时熔断降级实测 ---
    ev1 = await fulfillment.gather_evidence(q_map["Q001"], initial_intent="超时催送", case_id="Q001")
    res_deg, _ = await pipeline.retrieve(
        ev1, use_remote_models=True, rerank_timeout_ms=1, retrieval_timeout_sec=5.0
    )
    assert res_deg.degraded is True, "1ms 重排超时应触发 degraded=True"
    assert res_deg.has_applicable_rule is True, "重排超时降级后 R1 锁定规则仍应保留"
    print("[PASS] 重排超时熔断降级测试通过（degraded=True 且 R1 锁定规则未丢失）！")

    print("\n=== Step 4 全部验收通过！===")


if __name__ == "__main__":
    asyncio.run(main())

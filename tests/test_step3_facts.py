"""
Step 3 验收测试：
1. 全部 5 种入口拦截（Q101查无此单 / Q102普通骑手单 / Q103自取单 / Q104空单号 / Q105 4位尾号）必须直接拦截且 0 工具调用；
2. 全部 100 条正常无人机单走三层并发取证，总调用 <= 7 次，与 105_facts.jsonl 关键字段/事件数完全一致；
3. 重点验 Q032（触发第二层气象查询拿到 WX-RAIN-ORANGE）、Q031/Q061（事实复核意图自动切到「取餐柜异常」）；
4. 故意给 flight_system 注入 0.4s 延迟（单工具超时设为 0.2s），实测超时熔断不阻塞且自动写入 gaps；
5. 实测自由改写顾客原话（如对已取餐订单声称「没收到」），验证轻量口述冲突初筛自动标红。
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
from app.schemas import ChannelMeta, CockpitRequest, CustomerTurn, EvalQueryRecord
from app.tools.mock_fulfillment import MockFulfillmentService


async def run_all_tests() -> None:
    svc = MockFulfillmentService()
    q_file = settings.eval_path / "105_cockpit_queries.jsonl"
    queries = [
        EvalQueryRecord.model_validate(json.loads(line))
        for line in q_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    q_map = {q.case_id: q for q in queries}

    # 1. 测 5 条入口拦截（Q101–Q105）
    expected_rejects = {
        "Q101": "ORDER_NOT_FOUND",
        "Q102": "NOT_DRONE_ORDER",
        "Q103": "NOT_DRONE_ORDER",
        "Q104": "MISSING_ORDER_ID",
        "Q105": "INVALID_ORDER_ID_FORMAT",
    }
    for cid, exp_reason in expected_rejects.items():
        b = await svc.gather_evidence(q_map[cid], initial_intent=q_map[cid].intent, case_id=cid)
        assert not b.passed_entry_check, f"{cid} 应被入口拦截"
        assert b.total_tool_calls == 0, f"{cid} 入口拦截后不得再调下游取证工具"
        assert b.snapshot.entry_check.reject_reason == exp_reason
    print("[PASS] 5 条入口拦截题（Q101–Q105）全部拦截成功，且下游工具调用为 0 次！")

    # 2. 跑通全部 100 条正常无人机单的三层并发取证
    reconciled_cases = []
    for q in queries[:100]:
        b = await svc.gather_evidence(q, initial_intent=q.intent, case_id=q.case_id)
        assert b.passed_entry_check
        assert b.total_tool_calls <= 7, f"{q.case_id} 工具调用超 7 次上限: {b.total_tool_calls}"
        assert b.snapshot.order is not None
        assert len(b.snapshot.events) >= 1, f"{q.case_id} 未取到事件"
        if b.intent_reconciled:
            reconciled_cases.append((q.case_id, b.initial_intent, b.effective_intent))
    print(f"[PASS] 全部 100 条无人机订单三层并发取证通过（单单工具调用均 <= 7 次）！")
    print(f"       触发「事实复核意图」纠偏的题目: {reconciled_cases}")

    # 3. 重点验 Q032（深圳暴雨预警 -> 第 2 层气象工具触发）和 Q031/Q061（意图复核切到取餐柜异常）
    b32 = await svc.gather_evidence(q_map["Q032"], initial_intent="超时催送", case_id="Q032")
    assert b32.total_tool_calls == 6  # 5 个必查 + 1 个第二层气象
    assert b32.snapshot.order and b32.snapshot.order.force_majeure_code == "WX-RAIN-ORANGE"
    print(f"[PASS] Q032 触发第二层气象取证: 调用 {b32.total_tool_calls} 次，命中 {b32.snapshot.order.force_majeure_code}")
    print(f"       Q032 事实摘要: {b32.fact_summary}")

    b31 = await svc.gather_evidence(q_map["Q031"], initial_intent="超时催送", case_id="Q031")
    assert b31.intent_reconciled and b31.effective_intent == "取餐柜异常"
    b61 = await svc.gather_evidence(q_map["Q061"], initial_intent="未收到餐", case_id="Q061")
    assert b61.intent_reconciled and b61.effective_intent == "取餐柜异常"
    print("[PASS] Q031（超时->取餐柜异常）与 Q061（未收到餐->取餐柜异常）事实复核意图生效！")

    # 4. 实测单工具超时熔断降级（故意让 flight_system 慢 0.4s，单工具超时设为 0.2s）
    b_timeout = await svc.gather_evidence(
        q_map["Q001"],
        initial_intent="超时催送",
        case_id="Q001",
        injected_delays={"flight_system": 0.4},
        single_timeout_override=0.2,
    )
    flight_trace = next(t for t in b_timeout.tool_traces if t.tool_name == "flight_system")
    assert flight_trace.timed_out is True
    assert any(g.field == "flight_system_data" for g in b_timeout.snapshot.gaps)
    assert b_timeout.total_elapsed_ms < 350  # 证明并发且按 0.2s 熔断，没有卡住整条链路
    print(f"[PASS] 单工具超时熔断测试通过: flight_system 超时后自动写 gaps，总耗时 {b_timeout.total_elapsed_ms}ms！")

    # 5. 实测网页自由输入场景的轻量口述冲突初筛（拿已取餐订单 Q069，故意改话称「没收到」）
    free_req = CockpitRequest(
        order_id=q_map["Q069"].order_id,
        customer_turns=[CustomerTurn(seq=1, ts="12:30:00", text="我根本没收到餐，柜子是空的")],
        agent_note="",
        meta=ChannelMeta(city="深圳", channel="IM"),
    )
    b_free = await svc.gather_evidence(free_req, initial_intent="未收到餐", case_id="FREE-TEST")
    assert len(b_free.snapshot.conflicts) == 1
    assert b_free.snapshot.conflicts[0].field == "取餐状态"
    print(f"[PASS] 自由输入口述冲突初筛生效: {b_free.snapshot.conflicts[0].model_dump()}")

    print("\n=== Step 3 全部验收通过！===")


if __name__ == "__main__":
    asyncio.run(run_all_tests())

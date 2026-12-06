"""
Step 6 Web API 验收测试：
1. GET /               -> 座舱双栏演示网页可正常打开
2. GET /api/health     -> 知识库版本与模型健康检查
3. GET /api/cases      -> 105 条预置座舱题加载
4. POST /api/adjudicate -> 入口拦截（Q102）+ 真大模型在线裁定（Q001）
5. POST /api/confirm   -> 坐席确认采纳 + 幂等防重刷 + 修改超上限二次拦回 + 分歧台账入库
6. GET /api/divergences -> 分歧台账查询接口
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import httpx

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

import app.main as main_module  # noqa: E402
from app.feedback.ledger import FeedbackLedgerStore  # noqa: E402


async def run_tests() -> None:
    print("=== Step 6 Web API 全链路验收测试 ===")

    # 使用临时台账库，避免测试数据污染正式本地库
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_ledger = FeedbackLedgerStore(db_path=Path(tmpdir) / "test_web_ledger.db")
        main_module.ledger_store = tmp_ledger
        main_module.telemetry.reset()

        transport = httpx.ASGITransport(app=main_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. GET /
            r_ui = await client.get("/")
            assert r_ui.status_code == 200, f"GET / 失败: {r_ui.status_code}"
            assert "美团无人机" in r_ui.text and "/api/adjudicate" in r_ui.text
            print("[PASS] 1. GET / 返回座舱双栏演示页 HTML")

            # 2. GET /api/health
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            h = r_health.json()
            assert h["ok"] is True
            assert h["kb_version"] == "v1.0.0"
            print(f"[PASS] 2. GET /api/health OK | kb={h['kb_version']} | llm={h['llm_model']} | mock={h['mock_llm_mode']}")

            # 3. GET /api/cases
            r_cases = await client.get("/api/cases")
            assert r_cases.status_code == 200
            c_data = r_cases.json()
            assert c_data["total"] == 105, f"预期 105 题，实际 {c_data['total']}"
            case_map = {c["case_id"]: c for c in c_data["cases"]}
            print("[PASS] 3. GET /api/cases 成功返回 105 条预置座舱测试题")

            # 4a. POST /api/adjudicate (入口拦截 Q102)
            q102 = case_map["Q102"]
            r_102 = await client.post(
                "/api/adjudicate",
                json={
                    "case_id": "Q102",
                    "request": {
                        "order_id": q102["order_id"],
                        "customer_turns": q102["customer_turns"],
                        "agent_note": q102.get("agent_note", ""),
                        "meta": q102["meta"],
                    },
                },
            )
            assert r_102.status_code == 200, r_102.text
            d102 = r_102.json()
            assert d102["evidence"]["passed_entry_check"] is False
            assert d102["adjudication"]["stage_outcome"] == "REJECT_AT_ENTRY"
            print("[PASS] 4a. POST /api/adjudicate(Q102) 入口拦截直接拦回非无人机单")

            # 4b. POST /api/adjudicate (真大模型 Q001)
            q001 = case_map["Q001"]
            r_001 = await client.post(
                "/api/adjudicate",
                json={
                    "case_id": "Q001",
                    "request": {
                        "order_id": q001["order_id"],
                        "customer_turns": q001["customer_turns"],
                        "agent_note": q001.get("agent_note", ""),
                        "meta": q001["meta"],
                    },
                    "use_remote_retrieval": True,
                    "llm_timeout_sec": 18.0,
                },
            )
            assert r_001.status_code == 200, r_001.text
            d001 = r_001.json()
            adj001 = d001["adjudication"]
            assert adj001["stage_outcome"] == "ADJUDICATED", adj001
            assert adj001["compensation_amount_fen"] == 2000, adj001
            assert "COMP-TIMEOUT-001" in adj001["cited_rule_ids"], adj001
            print(
                f"[PASS] 4b. POST /api/adjudicate(Q001) 真模型裁定命中 | "
                f"金额={adj001['compensation_amount_fen']/100:.0f}元 | "
                f"规则={adj001['cited_rule_ids']} | 耗时={d001['meta']['total_elapsed_ms']:.0f}ms"
            )

            # 5a. POST /api/confirm (首次 ACCEPT + 二次幂等防重刷)
            confirm_payload = {
                "case_id": "Q001",
                "order_id": q001["order_id"],
                "seat_id": "SEAT-WEB-01",
                "decision": "ACCEPT",
                "reason": "",
                "adjudication_version": 1,
            }
            r_c1 = await client.post("/api/confirm", json=confirm_payload)
            assert r_c1.status_code == 200, r_c1.text
            rc1 = r_c1.json()["receipt"]
            assert rc1["duplicate_blocked"] is False
            assert rc1["accepted"] is True
            assert rc1["dry_run"] is True

            r_c2 = await client.post("/api/confirm", json=confirm_payload)
            assert r_c2.status_code == 200, r_c2.text
            rc2 = r_c2.json()["receipt"]
            assert rc2["duplicate_blocked"] is True
            assert rc2["idempotency_key"] == rc1["idempotency_key"]
            print(f"[PASS] 5a. POST /api/confirm 采纳与幂等防重刷通过 | key={rc1['idempotency_key']}")

            # 5b. POST /api/confirm (超过 200 元硬上限应被 Pydantic 返回 422；非法白名单动作应被二次复核返回 400)
            r_over = await client.post(
                "/api/confirm",
                json={
                    "case_id": "Q001",
                    "order_id": q001["order_id"],
                    "seat_id": "SEAT-WEB-01",
                    "decision": "MODIFY",
                    "reason": "测试超上限拦截",
                    "modified_action": "ACT-COUPON-NO-THRESHOLD",
                    "modified_refund_fen": 0,
                    "modified_coupon_fen": 99900,
                    "adjudication_version": 2,
                },
            )
            assert r_over.status_code == 422, f"预期 422，实际 {r_over.status_code}: {r_over.text}"
            r_bad_act = await client.post(
                "/api/confirm",
                json={
                    "case_id": "Q001",
                    "order_id": q001["order_id"],
                    "seat_id": "SEAT-WEB-01",
                    "decision": "MODIFY",
                    "reason": "测试非法动作拦截",
                    "modified_action": "ACT-NOT-IN-WHITELIST",
                    "modified_refund_fen": 0,
                    "modified_coupon_fen": 500,
                    "adjudication_version": 2,
                },
            )
            assert r_bad_act.status_code == 400, f"预期 400，实际 {r_bad_act.status_code}: {r_bad_act.text}"
            print(f"[PASS] 5b. POST /api/confirm 双重防线通过（超200元->422；非法动作->400: {r_bad_act.json()['detail']}）")

            # 5c. POST /api/confirm (合法 MODIFY 记入分歧台账)
            r_mod = await client.post(
                "/api/confirm",
                json={
                    "case_id": "Q001",
                    "order_id": q001["order_id"],
                    "seat_id": "SEAT-WEB-01",
                    "decision": "MODIFY",
                    "reason": "坐席人工改判测试",
                    "modified_action": "ACT-COUPON-NO-THRESHOLD",
                    "modified_refund_fen": 0,
                    "modified_coupon_fen": 800,
                    "adjudication_version": 3,
                },
            )
            assert r_mod.status_code == 200, r_mod.text

            # 6. GET /api/divergences & GET /api/metrics
            r_div = await client.get("/api/divergences")
            assert r_div.status_code == 200
            div_data = r_div.json()
            assert div_data["total"] == 1
            print(
                f"[PASS] 6. GET /api/divergences 返回分歧台账 | total={div_data['total']} | "
                f"类型={div_data['records'][0]['divergence_type']} | 归属={div_data['records'][0]['owner_module']}"
            )

            r_met = await client.get("/api/metrics")
            assert r_met.status_code == 200
            met = r_met.json()["metrics"]
            assert met["total_requests"] >= 2
            print(
                f"[PASS] 7. GET /api/metrics 返回实时监控指标 | total={met['total_requests']} | "
                f"P50={met['p50_ms']}ms | 单均成本={met['avg_cost_fen']:.4f}分 | 快速意图命中率={met['fast_intent_hit_rate']*100:.0f}%"
            )

            # 8. POST /api/adjudicate/stream (SSE 流式推送入口拦截与阶段进度)
            r_sse = await client.post(
                "/api/adjudicate/stream",
                json={
                    "case_id": "Q102-SSE",
                    "request": {
                        "order_id": q102["order_id"],
                        "customer_turns": q102["customer_turns"],
                        "agent_note": "",
                        "meta": q102["meta"],
                    },
                },
            )
            assert r_sse.status_code == 200
            assert "event: progress" in r_sse.text and "event: result" in r_sse.text
            print("[PASS] 8. POST /api/adjudicate/stream SSE 阶段流式推送验证通过")

            # 9. 坐席鉴权拦截（开启 API_AUTH_TOKEN 后无头返回 401，带正确头放行 200）
            orig_token = main_module.settings.api_auth_token
            try:
                main_module.settings.api_auth_token = "seat-secret-test"
                r_401 = await client.get("/api/metrics")
                assert r_401.status_code == 401
                r_200 = await client.get("/api/metrics", headers={"X-API-Token": "seat-secret-test"})
                assert r_200.status_code == 200
                print("[PASS] 9. X-API-Token 坐席鉴权护栏验证通过（无头->401，合法头->200）")
            finally:
                main_module.settings.api_auth_token = orig_token

            # 10. 订单号脱敏检查
            from app.observability import mask_order_id
            assert mask_order_id("6016371053020001") == "601637******0001"
            print("[PASS] 10. 审计日志订单号脱敏验证通过（6016371053020001 -> 601637******0001）")

    print("\nStep 6 Web API 全部验收通过！")


if __name__ == "__main__":
    asyncio.run(run_tests())

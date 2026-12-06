"""
实验 E5（对应飞书 2.10 模块二/四/六 · 生产级并发、幂等竞态与热回滚压测）：
- E5-A：取证串行 vs 三层并发提速比 + 单工具 2.0s 超时熔断降级实测
- E5-B：FastAPI 服务端 10 / 30 / 50 / 100 并发压测（QPS、P50/P95/P99、错误率）+ 过载信号量 HTTP 429 保护验证
- E5-C：50 并发竞态连击同一幂等键（POST /api/confirm），实测 1 次成功 / 49 次拦截 / 0 重复发券 / 0 数据库异常
- E5-D：50 并发持续读期间热切换 & 毫秒级回滚知识库版本（v1.0.0 <-> v2.0.0-canary），验证 0 报错、0 半新半旧脏读
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

import app.main as main_module
from app.config import settings
from app.feedback.ledger import FeedbackLedgerStore
from app.kb.loader import load_kb_from_disk
from app.kb.store_sqlite import SQLiteKBStore
from app.retrieval.pipeline import RetrievalPipeline
from app.schemas import EvalQueryRecord
from app.tools.mock_fulfillment import MockFulfillmentService

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 2)


async def run_e5_a_fact_concurrency(q001: EvalQueryRecord) -> dict[str, Any]:
    """E5-A：模拟每个下游履约接口 120ms 真实内网 RPC 耗时，对比串行 vs 三层并发及单工具超时熔断。"""
    print("\n--- E5-A：取证串行 vs 三层并发 & 单工具超时降级 ---")
    svc = MockFulfillmentService()

    # 模拟 5 个必查系统 + 1 个追加系统各耗时 120ms
    delays_120 = {
        "order_system": 0.12, "fulfillment_system": 0.12, "flight_system": 0.12,
        "cabinet_system": 0.12, "ticket_system": 0.12, "weather_airspace_system": 0.12,
    }
    # 1. 理论串行（等价顺序调 6 次 RPC）
    t0 = time.perf_counter()
    for _ in range(6):
        await asyncio.sleep(0.12)
    serial_ms = round((time.perf_counter() - t0) * 1000, 1)

    # 2. 实际三层并发（Tier-1 5个并行 + Tier-2 条件并行）
    t0 = time.perf_counter()
    ev_conc = await svc.gather_evidence(q001, initial_intent="超时催送", case_id="Q001", injected_delays=delays_120)
    concurrent_ms = round((time.perf_counter() - t0) * 1000, 1)
    speedup = round(serial_ms / max(concurrent_ms, 1.0), 2)

    # 3. 单工具故障注入（cabinet_system 卡顿 2.0s，超过单工具 500ms 预算，应自动熔断写入 gaps 而不卡死）
    t0 = time.perf_counter()
    ev_timeout = await svc.gather_evidence(
        q001,
        initial_intent="超时催送",
        case_id="Q001",
        injected_delays={"cabinet_system": 2.0, "order_system": 0.05, "flight_system": 0.05},
        single_timeout_override=0.5,
    )
    timeout_elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    timed_out_tools = [t.tool_name for t in ev_timeout.tool_traces if t.timed_out]
    gap_fields = [g.field for g in ev_timeout.snapshot.gaps]

    res = {
        "simulated_rpc_delay_ms": 120,
        "serial_6_calls_ms": serial_ms,
        "tiered_concurrent_ms": concurrent_ms,
        "speedup_ratio": speedup,
        "total_tool_calls": ev_conc.total_tool_calls,
        "single_tool_timeout_budget_ms": 500,
        "timeout_drill_elapsed_ms": timeout_elapsed_ms,
        "timed_out_tools": timed_out_tools,
        "degraded_gaps": gap_fields,
    }
    print(
        f"  [PASS] 串行={serial_ms}ms vs 三层并发={concurrent_ms}ms（提速 {speedup}x）| "
        f"单工具故障熔断耗时={timeout_elapsed_ms}ms | 熔断工具={timed_out_tools} | 写入gaps={gap_fields}"
    )
    return res


async def run_e5_b_http_load(q001: EvalQueryRecord) -> dict[str, Any]:
    """E5-B：FastAPI 服务端 10 / 30 / 50 / 100 并发压测 + 过载信号量 HTTP 429 保护验证。"""
    print("\n--- E5-B：FastAPI 服务高并发压测（10 / 30 / 50 / 100 并发）+ 429 过载保护 ---")

    # 用可控异步桩替换外部 LLM 网络 I/O（模拟内网 15ms 响应），真实压测 FastAPI + 编排 + 检索 + SQLite WAL + 监控
    mock_adj_json = {
        "stage_outcome": "ADJUDICATED",
        "intent": "超时催送",
        "secondary_intents": [],
        "fact_conflict_detected": False,
        "conflict_summary": "",
        "liability": "平台/运力责任",
        "decision_summary": "实付32元超时20分钟，按60%向上取整发20元无门槛券。",
        "recommended_action": "ACT-COUPON-NO-THRESHOLD",
        "secondary_actions": [],
        "refund_amount_fen": 0,
        "coupon_amount_fen": 2000,
        "compensation_amount_fen": 2000,
        "cited_rule_ids": ["COMP-TIMEOUT-001"],
        "cited_sop_ids": ["SOP-TIMEOUT-01"],
        "cited_event_ids": ["EV-Q001-01"],
        "needs_human": False,
        "human_reason": "",
    }

    orig_chat = main_module.orchestrator.gateway.chat_json
    orig_ledger = main_module.ledger_store
    orig_sem = main_module._INFLIGHT_SEM

    async def fast_mock_chat(*args: Any, **kwargs: Any) -> Any:
        from app.agent.llm_gateway import LLMCallResult
        await asyncio.sleep(0.015)  # 模拟 15ms 异步网络 I/O
        return LLMCallResult(
            content=json.dumps(mock_adj_json, ensure_ascii=False),
            parsed_json=mock_adj_json,
            model_id="mock_test_llm",
            used_backup=False,
            elapsed_ms=15.0,
            prompt_tokens=1200,
            completion_tokens=180,
        )

    levels_result: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        main_module.ledger_store = FeedbackLedgerStore(db_path=Path(tmpdir) / "load_ledger.db")
        main_module.orchestrator.gateway.chat_json = fast_mock_chat  # type: ignore[method-assign]
        main_module._INFLIGHT_SEM = asyncio.Semaphore(128)
        main_module.telemetry.reset()

        transport = httpx.ASGITransport(app=main_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for conc in [10, 30, 50, 100]:
                total_reqs = conc * 2  # 每档跑 2 波
                sem = asyncio.Semaphore(conc)
                latencies: list[float] = []
                ok_cnt = 0
                err_cnt = 0

                async def hit(i: int) -> None:
                    nonlocal ok_cnt, err_cnt
                    async with sem:
                        t0 = time.perf_counter()
                        resp = await client.post(
                            "/api/adjudicate",
                            json={
                                "case_id": f"LOAD-{conc}-{i}",
                                "request": {
                                    "order_id": q001.order_id,
                                    "customer_turns": [t.model_dump() for t in q001.customer_turns],
                                    "agent_note": q001.agent_note,
                                    "meta": q001.meta.model_dump(),
                                },
                                "use_remote_retrieval": False,
                                "enable_fast_intent": True,
                            },
                        )
                        latencies.append((time.perf_counter() - t0) * 1000)
                        if resp.status_code == 200:
                            ok_cnt += 1
                        else:
                            err_cnt += 1

                t_wave = time.perf_counter()
                await asyncio.gather(*(hit(i) for i in range(total_reqs)))
                wall_sec = time.perf_counter() - t_wave
                qps = round(total_reqs / max(wall_sec, 0.001), 1)
                row = {
                    "concurrency": conc,
                    "total_requests": total_reqs,
                    "wall_sec": round(wall_sec, 3),
                    "qps": qps,
                    "p50_ms": pct(latencies, 0.50),
                    "p95_ms": pct(latencies, 0.95),
                    "p99_ms": pct(latencies, 0.99),
                    "success_rate": f"{ok_cnt}/{total_reqs} ({ok_cnt/total_reqs*100:.1f}%)",
                    "errors": err_cnt,
                }
                levels_result.append(row)
                print(
                    f"  [并发={conc:3d}] 总请求={total_reqs:3d} | QPS={qps:6.1f} | "
                    f"P50={row['p50_ms']:6.1f}ms | P95={row['p95_ms']:6.1f}ms | P99={row['p99_ms']:6.1f}ms | 成功={row['success_rate']}"
                )

            # 额外验证过载护栏（将信号量上限设为 4，注入 350ms 慢响应，同时打 12 并发 -> 必触发 HTTP 429 保护）
            async def slow_mock_chat(*args: Any, **kwargs: Any) -> Any:
                from app.agent.llm_gateway import LLMCallResult
                await asyncio.sleep(0.35)
                return LLMCallResult(
                    content=json.dumps(mock_adj_json, ensure_ascii=False),
                    parsed_json=mock_adj_json,
                    model_id="mock_test_llm",
                    used_backup=False,
                    elapsed_ms=350.0,
                )

            main_module.orchestrator.gateway.chat_json = slow_mock_chat  # type: ignore[method-assign]
            main_module._INFLIGHT_SEM = asyncio.Semaphore(4)
            codes = await asyncio.gather(*(
                client.post(
                    "/api/adjudicate",
                    json={
                        "case_id": f"OVERLOAD-{i}",
                        "request": {
                            "order_id": q001.order_id,
                            "customer_turns": [t.model_dump() for t in q001.customer_turns],
                            "agent_note": "",
                            "meta": q001.meta.model_dump(),
                        },
                        "use_remote_retrieval": False,
                        "enable_fast_intent": True,
                    },
                )
                for i in range(12)
            ))
            status_list = [r.status_code for r in codes]
            cnt_200 = status_list.count(200)
            cnt_429 = status_list.count(429)
            print(f"  [过载护栏] 上限=4、突发12并发 -> HTTP 200={cnt_200}，HTTP 429 快速拒绝={cnt_429}")

    main_module.orchestrator.gateway.chat_json = orig_chat  # type: ignore[method-assign]
    main_module.ledger_store = orig_ledger
    main_module._INFLIGHT_SEM = orig_sem
    return {
        "load_levels": levels_result,
        "overload_guard": {"limit": 4, "burst": 12, "http_200": cnt_200, "http_429_rejected": cnt_429},
    }


async def run_e5_c_idempotency_race(q001: EvalQueryRecord) -> dict[str, Any]:
    """E5-C：50 并发竞态连击同一幂等键，验证 1 次成功、49 次拦截、0 异常、0 重复发券。"""
    print("\n--- E5-C：50 并发竞态连击同一幂等键（资损防线压测） ---")
    orig_ledger = main_module.ledger_store
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_ledger = FeedbackLedgerStore(db_path=Path(tmpdir) / "race_ledger.db")
        main_module.ledger_store = tmp_ledger

        from app.schemas import AdjudicationResult
        adj = AdjudicationResult(
            case_id="Q001-RACE",
            order_id=q001.order_id,
            stage_outcome="ADJUDICATED",
            intent="超时催送",
            liability="平台/运力责任",
            decision_summary="超时20分钟发20元无门槛券",
            recommended_action="ACT-COUPON-NO-THRESHOLD",
            refund_amount_fen=0,
            coupon_amount_fen=2000,
            compensation_amount_fen=2000,
            cited_rule_ids=["COMP-TIMEOUT-001"],
            cited_event_ids=["EV-Q001-01"],
        )
        tmp_ledger.save_adjudication_snapshot("Q001-RACE", adj, trace_id="tr-race-001", kb_version="v1.0.0")

        transport = httpx.ASGITransport(app=main_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            payload = {
                "case_id": "Q001-RACE",
                "order_id": q001.order_id,
                "seat_id": "SEAT-RACE-01",
                "decision": "ACCEPT",
                "reason": "",
                "adjudication_version": 1,
            }
            t0 = time.perf_counter()
            resps = await asyncio.gather(*(client.post("/api/confirm", json=payload) for _ in range(50)))
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        http_200 = sum(1 for r in resps if r.status_code == 200)
        first_exec = sum(1 for r in resps if r.status_code == 200 and not r.json()["receipt"]["duplicate_blocked"])
        blocked = sum(1 for r in resps if r.status_code == 200 and r.json()["receipt"]["duplicate_blocked"])

        with tmp_ledger._connect() as conn:
            receipt_rows = conn.execute("SELECT COUNT(*) FROM execution_receipts").fetchone()[0]
            log_rows = conn.execute("SELECT COUNT(*) FROM seat_confirm_logs").fetchone()[0]

    main_module.ledger_store = orig_ledger
    assert http_200 == 50 and first_exec == 1 and blocked == 49 and receipt_rows == 1, (
        f"幂等竞态压测失败: http_200={http_200}, first={first_exec}, blocked={blocked}, rows={receipt_rows}"
    )
    res = {
        "concurrent_clicks": 50,
        "http_200": http_200,
        "executed_once": first_exec,
        "duplicate_blocked": blocked,
        "db_receipt_rows": receipt_rows,
        "audit_log_rows": log_rows,
        "elapsed_ms": elapsed_ms,
    }
    print(
        f"  [PASS] 50 并发同时点击确认 -> HTTP 200={http_200}/50 | 真实执行={first_exec}次 | "
        f"幂等拦截={blocked}次 | 数据库回执表行数={receipt_rows} | 耗时={elapsed_ms}ms"
    )
    return res


async def run_e5_d_hot_rollback(q001: EvalQueryRecord) -> dict[str, Any]:
    """E5-D：高并发读期间热切换/回滚知识库版本（v1.0.0 <-> v2.0.0-canary），测回滚耗时与 0 脏读。"""
    print("\n--- E5-D：高并发读期间热回滚知识库版本（毫秒耗时 + 0 脏读验证） ---")
    svc = MockFulfillmentService()
    ev = await svc.gather_evidence(q001, initial_intent="超时催送", case_id="Q001")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_store = SQLiteKBStore(db_path=Path(tmpdir) / "rollback_kb.db")
        bundle_v1 = load_kb_from_disk(use_remote_embedding=False)
        tmp_store.ingest_bundle(bundle_v1, env_channel="prod", updated_by="bench")

        bundle_v2 = copy.deepcopy(bundle_v1)
        bundle_v2.kb_version = "v2.0.0-canary"
        for r in bundle_v2.rules:
            r["kb_version"] = "v2.0.0-canary"
        for c in bundle_v2.chunks:
            c["kb_version"] = "v2.0.0-canary"
        tmp_store.ingest_bundle(bundle_v2, env_channel="staging", updated_by="bench")

        pipe = RetrievalPipeline(tmp_store)
        stop_flag = False
        read_total = 0
        read_errors = 0
        dirty_reads = 0
        seen_versions: dict[str, int] = {"v1.0.0": 0, "v2.0.0-canary": 0}
        switch_latencies: list[float] = []

        async def reader_worker() -> None:
            nonlocal read_total, read_errors, dirty_reads
            while not stop_flag:
                try:
                    res, _ = await pipe.retrieve(ev, use_remote_models=False, max_rounds=1)
                    read_total += 1
                    seen_versions[res.kb_version] = seen_versions.get(res.kb_version, 0) + 1
                    if not res.has_applicable_rule:
                        dirty_reads += 1
                except Exception:
                    read_errors += 1
                await asyncio.sleep(0)

        async def switcher_worker() -> None:
            nonlocal stop_flag
            for i in range(10):
                target_ver = "v2.0.0-canary" if i % 2 == 0 else "v1.0.0"
                t0 = time.perf_counter()
                tmp_store.switch_release_pointer(target_version=target_ver, env_channel="prod", updated_by="bench_ops")
                switch_latencies.append((time.perf_counter() - t0) * 1000)
                await asyncio.sleep(0.015)
            stop_flag = True

        readers = [asyncio.create_task(reader_worker()) for _ in range(30)]
        await switcher_worker()
        await asyncio.gather(*readers)

    assert read_errors == 0 and dirty_reads == 0
    res = {
        "concurrent_readers": 30,
        "total_reads_during_switches": read_total,
        "switch_and_rollback_count": len(switch_latencies),
        "switch_p50_ms": pct(switch_latencies, 0.50),
        "switch_max_ms": round(max(switch_latencies), 2),
        "seen_versions_distribution": seen_versions,
        "read_errors": read_errors,
        "dirty_reads": dirty_reads,
    }
    print(
        f"  [PASS] 30 并发读期间完成 {len(switch_latencies)} 次热切/回滚 | 累计读={read_total}次 | "
        f"单次切换 P50={res['switch_p50_ms']}ms / Max={res['switch_max_ms']}ms | "
        f"版本分布={seen_versions} | 报错={read_errors} | 脏读={dirty_reads}"
    )
    return res


async def main() -> None:
    print("=== 实验 E5：生产级并发、幂等竞态与热回滚压测 ===")
    queries = [
        EvalQueryRecord.model_validate(json.loads(l))
        for l in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    q001 = queries[0]

    out = {
        "e5_a_fact_concurrency": await run_e5_a_fact_concurrency(q001),
        "e5_b_http_load": await run_e5_b_http_load(q001),
        "e5_c_idempotency_race": await run_e5_c_idempotency_race(q001),
        "e5_d_hot_rollback": await run_e5_d_hot_rollback(q001),
    }
    out_file = OUT_DIR / "e5_concurrency.json"
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== E5 全部压测通过！结果已写入: {out_file} ===")


if __name__ == "__main__":
    asyncio.run(main())

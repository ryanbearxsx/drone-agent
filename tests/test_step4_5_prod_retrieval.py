"""
Step 4.5 生产级检索架构专项验收测试：
1. 领域自定义词典 + 停用词过滤验收（专词不切碎、否定词保留、废词过滤）；
2. 外置同义词表 cfg_synonyms 验收（SQLite 读写 + 8 类意图 tier1/all 分层）；
3. R1 通用 JSON 规则引擎验收（动态注入第 27 条虚拟规则免改 pipeline.py 直接命中）；
4. Query Embedding TTL/LRU 缓存 + 检索内部子阶段耗时 stage_timings_ms + 3 轮梯度改写验收；
5. 真实 PostgreSQL 16 + pgvector 端到端验收：PGVectorKBStore.ingest_bundle() +
   RetrievalPipeline(pg_store) 自动触发 HNSW 向量下推（vector_pushdown=1.0）。
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.config import settings
from app.kb.loader import load_kb_from_disk, tokenize_chinese
from app.kb.store_pgvector import PGVectorKBStore
from app.kb.store_sqlite import SQLiteKBStore
from app.retrieval.pipeline import RetrievalPipeline, match_rule_condition
from app.schemas import EvalQueryRecord
from app.tools.mock_fulfillment import MockFulfillmentService


def test_tokenizer_domain_dict_and_stopwords() -> None:
    sample = "顾客反馈前次仅发放了5元无门槛券，以及起降柜出现锁控卡死和WX-RAIN-ORANGE预警，未入柜。"
    toks = tokenize_chinese(sample).split()
    for must_have in ("无门槛券", "起降柜", "锁控卡死", "WX-RAIN-ORANGE", "未入柜"):
        assert must_have in toks, f"领域专词未被锁住: {must_have} not in {toks}"
    for must_drop in ("了", "以及", "和"):
        assert must_drop not in toks, f"停用词未被过滤: {must_drop} in {toks}"
    print(f"[PASS] 1. 领域自定义词典 + 停用词过滤生效 | tokens={toks}")


def test_external_synonyms_and_dynamic_rule_engine(store: SQLiteKBStore, ev_q001) -> None:
    syns = store.get_intent_synonyms()
    assert len(syns) == 8, f"期望 8 类意图同义词，实际 {len(syns)}"
    assert "分段赔付" in syns["超时催送"]["tier1"]
    assert "暴雨橙色预警" in syns["超时催送"]["all"]
    print(f"[PASS] 2. 外置同义词表 cfg_synonyms 加载正常（覆盖 {len(syns)} 类意图，共 {sum(len(v['all']) for v in syns.values())} 个词条）")

    # 动态注入一条全新虚拟规则 RULE-SYNTH-999（pipeline.py 中完全不存在该 rule_id！）
    synthetic_rule = {
        "rule_id": "RULE-SYNTH-999",
        "intent": "超时催送",
        "city": "ALL",
        "condition_json": {
            "match": {
                "all": [
                    {"field": "order.late_minutes", "gte": 10},
                    {"field": "order.paid_amount_fen", "gt": 1000},
                ]
            },
            "hit_reason": "动态规则命中: 超时{order.late_minutes}分且实付{order.paid_amount_fen}分",
        },
    }
    ok, reason = match_rule_condition(synthetic_rule, ev_q001.snapshot, ev_q001.effective_intent)
    assert ok and "动态规则命中" in reason, f"通用 JSON 规则引擎未命中动态规则: ok={ok}, reason={reason}"
    print(f"[PASS] 3. R1 通用 JSON 规则引擎动态验证通过（免改代码命中 RULE-SYNTH-999）: {reason}")


async def test_embed_cache_and_substage_timings(store: SQLiteKBStore, ev_q001) -> None:
    pipeline = RetrievalPipeline(store)
    pipeline.clear_caches()

    # 冷调用（真实云端 BGE-M3 + Rerank）
    res_cold, _ = await pipeline.retrieve(ev_q001, use_remote_models=True, rerank_timeout_ms=3000, retrieval_timeout_sec=6.0)
    t_cold = res_cold.stage_timings_ms
    assert t_cold.get("embed_cache_hit") == 0.0, f"首次应未命中缓存: {t_cold}"
    for key in ("snapshot_cache_ms", "r1_ms", "r2_bm25_ms", "embed_ms", "r3_r4_vec_ms", "rerank_ms", "total_ms"):
        assert key in t_cold, f"缺少子阶段耗时键 {key}: {t_cold}"

    # 热调用（同一查询命中 Query Embedding TTL/LRU 缓存）
    res_warm, _ = await pipeline.retrieve(ev_q001, use_remote_models=True, rerank_timeout_ms=3000, retrieval_timeout_sec=6.0)
    t_warm = res_warm.stage_timings_ms
    assert t_warm.get("embed_cache_hit") == 1.0, f"二次相同查询应命中 Embedding 缓存: {t_warm}"
    assert t_warm["embed_ms"] < 5.0, f"缓存命中 embed_ms 应 <5ms，实际 {t_warm['embed_ms']}"
    await pipeline.aclose()
    print(
        f"[PASS] 4. Query Embedding 缓存 + 子阶段埋点通过 | "
        f"冷查 embed_ms={t_cold['embed_ms']}ms -> 热查 embed_ms={t_warm['embed_ms']}ms | "
        f"完整埋点={t_warm}"
    )


async def test_real_pgvector_ingest_and_hnsw_pushdown(ev_q001, ev_q032) -> None:
    try:
        import pgserver  # type: ignore
        import psycopg  # type: ignore
    except ImportError:
        print("[SKIP] 5. 未安装 pgserver/psycopg，跳过真实 PG 下推测试")
        return

    with tempfile.TemporaryDirectory(prefix="pg_step45_") as tmpdir:
        pg = pgserver.get_server(tmpdir)
        dsn = pg.get_uri()
        try:
            ddl_sql = (CODING_ROOT / "sql" / "init_pgvector.sql").read_text(encoding="utf-8")
            with psycopg.connect(dsn, autocommit=True) as conn:
                conn.execute(ddl_sql)

            pg_store = PGVectorKBStore(dsn=dsn)
            bundle = load_kb_from_disk(use_remote_embedding=False)
            stats = pg_store.ingest_bundle(bundle, env_channel="prod", updated_by="step45_test")
            assert stats["rules"] == 26 and stats["chunks"] == 80 and stats["configs"] == 42 and stats["synonyms"] >= 60

            # 验证 PG 外置同义词表读写
            pg_syns = pg_store.get_intent_synonyms()
            assert len(pg_syns) == 8

            # 把 PGVectorKBStore 直接注入 RetrievalPipeline，验证自动触发 HNSW 向量下推！
            pg_pipeline = RetrievalPipeline(pg_store)
            res_pg_1, _ = await pg_pipeline.retrieve(ev_q001, use_remote_models=False)
            res_pg_32, dropped_32 = await pg_pipeline.retrieve(ev_q032, use_remote_models=False)
            await pg_pipeline.aclose()

            assert res_pg_1.stage_timings_ms.get("vector_pushdown") == 1.0, f"未触发 PG 向量下推: {res_pg_1.stage_timings_ms}"
            assert res_pg_1.has_applicable_rule is True
            assert "COMP-TIMEOUT-001" in [m.rule_id for m in res_pg_1.materials if m.citable]
            assert "COMP-EX-002" in [m.rule_id for m in res_pg_32.materials if m.citable]
            assert "CASE-001#c0" in dropped_32, f"PG 模式下未丢弃过时冲突案例 CASE-001: {dropped_32}"
            print(
                f"[PASS] 5. 真实 PostgreSQL 16 + pgvector 端到端通过 | "
                f"ingest={stats} | vector_pushdown=1.0 | "
                f"Q001={res_pg_1.stage_timings_ms} | Q032 丢弃={dropped_32}"
            )
        finally:
            pg.cleanup()


async def main() -> None:
    test_tokenizer_domain_dict_and_stopwords()

    store = SQLiteKBStore()
    fulfillment = MockFulfillmentService()
    queries = [
        EvalQueryRecord.model_validate(json.loads(l))
        for l in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    q_map = {q.case_id: q for q in queries}
    ev_q001 = await fulfillment.gather_evidence(q_map["Q001"], initial_intent=q_map["Q001"].intent, case_id="Q001")
    ev_q032 = await fulfillment.gather_evidence(q_map["Q032"], initial_intent=q_map["Q032"].intent, case_id="Q032")

    test_external_synonyms_and_dynamic_rule_engine(store, ev_q001)
    await test_embed_cache_and_substage_timings(store, ev_q001)
    await test_real_pgvector_ingest_and_hnsw_pushdown(ev_q001, ev_q032)

    print("\n=== Step 4.5 全部生产级检索架构验收通过！===")


if __name__ == "__main__":
    asyncio.run(main())

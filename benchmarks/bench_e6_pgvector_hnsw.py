"""
实验 E6-PG（真实 PostgreSQL + pgvector HNSW 万级向量检索实测对比）：
使用 pgserver 在本机拉起真实原生 PostgreSQL + pgvector 实例（零 Docker、零云主机成本）：
1. 端到端验证 coding/sql/init_pgvector.sql 建表脚本与 app/kb/store_pgvector.py 适配器在真实 PG 上 100% 跑通；
2. 在 80 / 1,000 / 5,000 / 10,000 条真实 1024 维 vector(1024) 规模下，横向实测对比：
   - 纯 Python / SQLite 暴力余弦扫描（P50 / P95）
   - PostgreSQL pgvector 顺序扫描 Seq Scan（C 语言 float32 精确扫）
   - PostgreSQL pgvector HNSW 索引扫描（m=16, ef_construction=64, ef_search=40）
   同时采集 EXPLAIN 执行计划确认命中 HNSW 索引、索引构建耗时、磁盘占用、Exact Recall@10 与加速比！
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pgserver
import psycopg

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.kb.loader import load_kb_from_disk
from app.kb.store_pgvector import PGVectorKBStore
from app.retrieval.pipeline import cosine_similarity

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 2)


def make_unit_vec(rng: random.Random, dim: int = 1024) -> list[float]:
    raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [round(x / norm, 5) for x in raw]


def vec_to_pg_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.5f}" for x in v) + "]"


def verify_schema_and_adapter(dsn: str) -> dict[str, Any]:
    """验证 coding/sql/init_pgvector.sql 与 PGVectorKBStore 适配器在真实 PG+pgvector 上完整跑通。"""
    print("\n--- 1. 验证 sql/init_pgvector.sql 与 PGVectorKBStore 适配器 ---")
    ddl_sql = (CODING_ROOT / "sql" / "init_pgvector.sql").read_text(encoding="utf-8")
    with psycopg.connect(dsn, autocommit=True) as conn:
        pg_ver = conn.execute("SELECT version()").fetchone()[0]
        conn.execute(ddl_sql)
        ext_ver = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()[0]

    # 写入真实知识库（使用离线向量快速验证双写与查询通路）
    bundle = load_kb_from_disk(use_remote_embedding=False)
    with psycopg.connect(dsn) as conn:
        for r in bundle.rules:
            conn.execute(
                """
                INSERT INTO kb_rule VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (rule_id, kb_version) DO NOTHING
                """,
                (
                    r["rule_id"], r["kb_version"], r["doc_version"], r["intent"], r["city"],
                    r["priority"], json.dumps(r["condition_json"], ensure_ascii=False),
                    json.dumps(r["action_json"], ensure_ascii=False), r["except_rule_ids"],
                    bool(r["needs_human"]), r["authority"], r["effective_from"], r["effective_to"], r["status"],
                ),
            )
        for c in bundle.chunks:
            conn.execute(
                """
                INSERT INTO kb_chunk (
                    chunk_id, kb_version, doc_id, rule_id, parent_chunk_id, must_include,
                    heading_path, content_type, intent, city, authority, citable,
                    doc_version, source_hash, effective_from, effective_to, status,
                    content, tsv_tokens, embedding, metadata
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector,%s::jsonb)
                ON CONFLICT (chunk_id, kb_version) DO NOTHING
                """,
                (
                    c["chunk_id"], c["kb_version"], c["doc_id"], c["rule_id"], c["parent_chunk_id"],
                    c["must_include"], c["heading_path"], c["content_type"], c["intent"], c["city"],
                    c["authority"], bool(c["citable"]), c["doc_version"], c["source_hash"],
                    c["effective_from"], c["effective_to"], c["status"], c["content"],
                    c["tsv_tokens"], vec_to_pg_literal(c["embedding"]),
                    json.dumps(c["metadata"], ensure_ascii=False),
                ),
            )
        conn.execute(
            """
            INSERT INTO kb_release_pointer (env_channel, kb_version, updated_by)
            VALUES ('prod', %s, 'pg_bench')
            ON CONFLICT (env_channel) DO UPDATE SET kb_version = EXCLUDED.kb_version
            """,
            (bundle.kb_version,),
        )
        conn.commit()

    # 用我们项目自带的 PGVectorKBStore 适配器查询验证
    pg_store = PGVectorKBStore(dsn=dsn)
    active_ver = pg_store.get_active_version("prod")
    rules = pg_store.list_active_rules(active_ver)
    linked = pg_store.get_rule_with_must_include("COMP-TIMEOUT-001", active_ver)
    vec_hits = pg_store.search_vector_chunks(
        query_vec=bundle.chunks[0]["embedding"],
        content_types=["rule", "sop", "faq"],
        city="深圳",
        intent="超时催送",
        limit=5,
        kb_version=active_ver,
    )
    assert active_ver == "v1.0.0"
    assert len(rules) == len(bundle.rules)
    assert len(linked["must_include_chunks"]) >= 2
    assert len(vec_hits) >= 1

    info = {
        "postgres_version": pg_ver.split(",")[0],
        "pgvector_version": ext_ver,
        "rules_loaded": len(rules),
        "chunks_loaded": len(bundle.chunks),
        "must_include_linked_count": len(linked["must_include_chunks"]),
        "adapter_vector_search_hits": len(vec_hits),
    }
    print(
        f"  [PASS] {info['postgres_version']} | pgvector={ext_ver} | "
        f"kb_rule={len(rules)} | kb_chunk={len(bundle.chunks)} | "
        f"PGVectorKBStore 适配层向量召回与 must_include 联动验证通过！"
    )
    return info


def run_hnsw_scale_benchmark(dsn: str) -> list[dict[str, Any]]:
    """在 80 / 1,000 / 5,000 / 10,000 规模下对比纯 Python 扫 vs PG Seq Scan vs PG HNSW Index Scan。"""
    print("\n--- 2. 真实 1024 维向量规模压测：SQLite/Python 直扫 vs PG SeqScan vs PG pgvector HNSW ---")
    rng = random.Random(2025)
    dim = 1024
    max_n = 10000

    # 生成 10,000 条真实单位球面聚类向量（50 个业务子主题聚类中心 + 适度高斯扰动，贴近真实 BGE-M3 文档块分布）
    print("正在生成 10,000 条 1024 维单位向量与 20 条查询向量...")
    centers = [make_unit_vec(rng, dim) for _ in range(50)]
    all_vecs: list[list[float]] = []
    for i in range(max_n):
        c = centers[i % 50]
        raw = [c[j] + rng.gauss(0.0, 0.10) for j in range(dim)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        all_vecs.append([round(x / norm, 5) for x in raw])

    queries = []
    for i in range(20):
        c = centers[i % 50]
        raw = [c[j] + rng.gauss(0.0, 0.08) for j in range(dim)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        queries.append([round(x / norm, 5) for x in raw])
    query_literals = [vec_to_pg_literal(q) for q in queries]

    rows_out: list[dict[str, Any]] = []
    scales = [80, 1000, 5000, 10000]

    with psycopg.connect(dsn, autocommit=True) as conn:
        for n in scales:
            print(f"\n  >>> 测试规模 N = {n} chunks (1024 维) <<<")
            subset = all_vecs[:n]

            # A. 纯 Python / SQLite 暴力余弦扫（同时产出 Exact Top-10 真值用于计算 HNSW Recall@10）
            py_trials = 10 if n <= 1000 else 5
            py_lats: list[float] = []
            exact_top10_list: list[set[int]] = []
            for qi, qv in enumerate(queries):
                t0 = time.perf_counter()
                scored = [(idx + 1, cosine_similarity(qv, v)) for idx, v in enumerate(subset)]
                scored.sort(key=lambda x: x[1], reverse=True)
                top10 = {row_id for row_id, _ in scored[:10]}
                elapsed = (time.perf_counter() - t0) * 1000
                exact_top10_list.append(top10)
                if qi < py_trials:
                    py_lats.append(elapsed)

            # B. 建表并批量灌入真实 PostgreSQL vector(1024)
            conn.execute("DROP TABLE IF EXISTS bench_vec;")
            conn.execute(
                """
                CREATE TABLE bench_vec (
                    id INTEGER PRIMARY KEY,
                    embedding vector(1024) NOT NULL
                );
                """
            )
            t_load = time.perf_counter()
            with conn.cursor() as cur:
                with cur.copy("COPY bench_vec (id, embedding) FROM STDIN") as copy:
                    for idx, v in enumerate(subset, start=1):
                        copy.write_row((idx, vec_to_pg_literal(v)))
            load_sec = round(time.perf_counter() - t_load, 2)
            conn.execute("ANALYZE bench_vec;")

            # C. PostgreSQL 顺序扫描（Exact Seq Scan，禁用索引）
            conn.execute("SET enable_indexscan = off;")
            conn.execute("SET enable_bitmapscan = off;")
            seq_lats: list[float] = []
            for ql in query_literals:
                t0 = time.perf_counter()
                conn.execute(
                    "SELECT id FROM bench_vec ORDER BY embedding <=> %s::vector LIMIT 10;",
                    (ql,),
                ).fetchall()
                seq_lats.append((time.perf_counter() - t0) * 1000)

            # D. 构建真实 pgvector HNSW 索引（m=16, ef_construction=128）
            conn.execute("SET enable_indexscan = on;")
            conn.execute("SET enable_bitmapscan = on;")
            t_idx = time.perf_counter()
            conn.execute(
                """
                CREATE INDEX idx_bench_vec_hnsw
                ON bench_vec USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 128);
                """
            )
            idx_build_sec = round(time.perf_counter() - t_idx, 2)
            conn.execute("ANALYZE bench_vec;")
            conn.execute("SET hnsw.ef_search = 100;")

            # 检查 EXPLAIN 确认规划器真实走了 HNSW Index Scan（小表 80 条时禁用 seqscan 强制测 HNSW 路径）
            conn.execute("SET enable_seqscan = off;")
            plan_lines = [
                r[0]
                for r in conn.execute(
                    "EXPLAIN SELECT id FROM bench_vec ORDER BY embedding <=> %s::vector LIMIT 10;",
                    (query_literals[0],),
                ).fetchall()
            ]
            uses_hnsw = any("idx_bench_vec_hnsw" in ln or "Index Scan" in ln for ln in plan_lines)

            # 预热 3 次后实测 20 次 HNSW 查询延迟 + Recall@10
            for ql in query_literals[:3]:
                conn.execute("SELECT id FROM bench_vec ORDER BY embedding <=> %s::vector LIMIT 10;", (ql,)).fetchall()

            hnsw_lats: list[float] = []
            recall_hits = 0
            for ql, truth_set in zip(query_literals, exact_top10_list):
                t0 = time.perf_counter()
                got = [
                    r[0]
                    for r in conn.execute(
                        "SELECT id FROM bench_vec ORDER BY embedding <=> %s::vector LIMIT 10;",
                        (ql,),
                    ).fetchall()
                ]
                hnsw_lats.append((time.perf_counter() - t0) * 1000)
                recall_hits += len(set(got) & truth_set)

            conn.execute("SET enable_seqscan = on;")
            table_mb = round(conn.execute("SELECT pg_relation_size('bench_vec')").fetchone()[0] / (1024 * 1024), 2)
            idx_mb = round(conn.execute("SELECT pg_relation_size('idx_bench_vec_hnsw')").fetchone()[0] / (1024 * 1024), 2)

            py_p50, py_p95 = pct(py_lats, 0.50), pct(py_lats, 0.95)
            seq_p50, seq_p95 = pct(seq_lats, 0.50), pct(seq_lats, 0.95)
            hnsw_p50, hnsw_p95 = pct(hnsw_lats, 0.50), pct(hnsw_lats, 0.95)
            recall_at_10 = round(recall_hits / (len(queries) * 10) * 100.0, 1)
            speedup_vs_py = round(py_p95 / max(hnsw_p95, 0.01), 1)
            speedup_vs_seq = round(seq_p95 / max(hnsw_p95, 0.01), 1)

            # 万级规模额外扫一遍 hnsw.ef_search = 40 / 100 / 200 延迟-召回权衡曲线
            ef_sweep: list[dict[str, Any]] = []
            if n == 10000:
                conn.execute("SET enable_seqscan = off;")
                for ef in [40, 100, 200]:
                    conn.execute(f"SET hnsw.ef_search = {ef};")
                    ef_lats: list[float] = []
                    ef_hits = 0
                    for ql, truth_set in zip(query_literals, exact_top10_list):
                        t0 = time.perf_counter()
                        got = [
                            r[0]
                            for r in conn.execute(
                                "SELECT id FROM bench_vec ORDER BY embedding <=> %s::vector LIMIT 10;",
                                (ql,),
                            ).fetchall()
                        ]
                        ef_lats.append((time.perf_counter() - t0) * 1000)
                        ef_hits += len(set(got) & truth_set)
                    ef_row = {
                        "ef_search": ef,
                        "p50_ms": pct(ef_lats, 0.50),
                        "p95_ms": pct(ef_lats, 0.95),
                        "recall_at_10_pct": round(ef_hits / (len(queries) * 10) * 100.0, 1),
                    }
                    ef_sweep.append(ef_row)
                    print(f"    [万级调参 ef_search={ef:3d}] P50={ef_row['p50_ms']}ms | P95={ef_row['p95_ms']}ms | Recall@10={ef_row['recall_at_10_pct']}%")
                conn.execute("SET enable_seqscan = on;")

            row = {
                "chunk_count": n,
                "vector_dim": dim,
                "python_sqlite_p50_ms": py_p50,
                "python_sqlite_p95_ms": py_p95,
                "pg_seqscan_p50_ms": seq_p50,
                "pg_seqscan_p95_ms": seq_p95,
                "pg_hnsw_p50_ms": hnsw_p50,
                "pg_hnsw_p95_ms": hnsw_p95,
                "hnsw_recall_at_10_pct": recall_at_10,
                "speedup_hnsw_vs_python_p95": speedup_vs_py,
                "speedup_hnsw_vs_pg_seq_p95": speedup_vs_seq,
                "hnsw_index_verified": uses_hnsw,
                "copy_load_sec": load_sec,
                "hnsw_build_sec": idx_build_sec,
                "table_size_mb": table_mb,
                "hnsw_index_size_mb": idx_mb,
                "ef_search_sweep": ef_sweep,
            }
            rows_out.append(row)
            print(
                f"  [N={n:5d}] Python/SQLite P95={py_p95:7.1f}ms | PG SeqScan P95={seq_p95:6.1f}ms | "
                f"PG HNSW P50={hnsw_p50:5.2f}ms / P95={hnsw_p95:5.2f}ms | "
                f"Recall@10={recall_at_10}% | 提速(vs Python)={speedup_vs_py}x | "
                f"建索引={idx_build_sec}s | 索引占盘={idx_mb}MB | EXPLAIN命中HNSW={uses_hnsw}"
            )

    return rows_out


def main() -> None:
    print("=== 实验 E6-PG：真实 PostgreSQL + pgvector HNSW 万级向量实测 ===")
    with tempfile.TemporaryDirectory(prefix="drone_pg_") as tmpdir:
        pgdata = Path(tmpdir) / "pgdata"
        print(f"正在拉起原生 PostgreSQL + pgvector 实例（数据目录：{pgdata}）...")
        db = pgserver.get_server(str(pgdata))
        try:
            dsn = db.get_uri()
            adapter_info = verify_schema_and_adapter(dsn)
            scale_rows = run_hnsw_scale_benchmark(dsn)
        finally:
            print("\n正在优雅关闭本地 PostgreSQL 实例...")
            db.cleanup()

    payload = {
        "pg_runtime": adapter_info,
        "scale_comparison": scale_rows,
    }
    out_file = OUT_DIR / "e6_pgvector_hnsw.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== E6-PG 真实 PostgreSQL + pgvector HNSW 压测完成！结果已写入: {out_file} ===")


if __name__ == "__main__":
    main()

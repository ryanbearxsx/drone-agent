"""
实验 E2（对应飞书 2.10 模块三 RAG 核心）：
1. 100 题全量 RAG 四组消融实验（全部使用真实云端 BAAI/bge-m3 1024 维查询向量，绝不用哈希假向量）：
   - Baseline A：纯向量检索 Top 5（关闭 R1、BM25、must_include）
   - Baseline B：BM25 + 向量 RRF 融合（关闭 R1、must_include）
   - Baseline C：四路召回但关闭 must_include（验证强逻辑关联条款丢多少）
   - Production D：完整生产四路（R1 + BM25 + 向量 + must_include + 过时案例防毒）
2. 真实云端 BAAI/bge-reranker-v2-m3 重排阈值敏感性实验（0.20 / 0.35 / 0.50）：
   - 跨 8 类意图分层抽样 24 题（含 Q001、Q088、Q031、Q032 等代表样本）
   - 对比「无 R1/must_include 豁免保护」vs「有豁免保护」在各阈值下的核心规则误杀率与噪声过滤率
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.config import settings
from app.kb.loader import fetch_embeddings
from app.kb.store_sqlite import SQLiteKBStore
from app.retrieval.pipeline import RetrievalPipeline
from app.schemas import AdjudicationResult, EvalQueryRecord
from app.tools.mock_fulfillment import MockFulfillmentService

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


async def run_e2() -> None:
    print("=== 实验 E2：100 题全量 RAG 消融 + 真 Reranker 阈值敏感性实验 ===")
    store = SQLiteKBStore()
    fulfillment = MockFulfillmentService()
    pipeline = RetrievalPipeline(store)

    queries = [
        EvalQueryRecord.model_validate(json.loads(l))
        for l in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    gts = {
        g.case_id: g
        for g in (
            AdjudicationResult.model_validate(json.loads(l))
            for l in (settings.eval_path / "105_ground_truth.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    drone_cases = [q for q in queries if q.case_type != "入口拦截"]

    # 1. 先并发跑完 100 题事实取证，并一次性批量拉取 100 条真实云端 BGE-M3 查询向量（仅需 2-3 次 HTTP 请求）
    evidences = []
    query_texts = []
    for q in drone_cases:
        ev = await fulfillment.gather_evidence(q, initial_intent=q.intent, case_id=q.case_id)
        evidences.append((q, ev))
        query_texts.append(f"意图：{ev.effective_intent}。{ev.fact_summary}")

    print(f"正在批量拉取 {len(query_texts)} 条真实 BGE-M3 1024 维查询向量...")
    t0 = time.perf_counter()
    all_vecs, emb_mode = fetch_embeddings(query_texts, use_remote=True)
    vec_cache = dict(zip(query_texts, all_vecs))
    print(f"向量拉取完成 | 模式={emb_mode} | 耗时={(time.perf_counter()-t0)*1000:.0f}ms")

    # 注入查询向量缓存，让消融实验 4 组方案共享完全一致的真实 BGE-M3 向量（公平对照且秒级跑完）
    async def cached_embed(text: str, use_remote: bool = True) -> list[float]:
        return vec_cache[text]

    pipeline._embed_query = cached_embed  # type: ignore[method-assign]

    # 2. 跑 4 组 100 题消融实验
    configs = [
        ("A. 纯向量 Top 5（无R1/无BM25/无must_include）", False, False, False),
        ("B. BM25 + 向量 RRF（无R1/无must_include）", False, True, False),
        ("C. 四路召回（关闭 must_include 关联保护）", True, True, False),
        ("D. 完整生产四路（R1 + BM25 + 向量 + must_include）", True, True, True),
    ]

    ablation_rows: list[dict[str, Any]] = []
    for label, en_r1, en_bm25, en_mi in configs:
        primary_hits = 0
        full_hits = 0
        ex_total = 0
        ex_hits = 0
        t_s = time.perf_counter()

        for q, ev in evidences:
            gt = gts[q.case_id]
            res, _ = await pipeline.retrieve(
                evidence=ev,
                use_remote_models=False,  # 已注入真实 BGE-M3 向量，此处测召回结构本身差异
                enable_r1=en_r1,
                enable_bm25=en_bm25,
                enable_must_include=en_mi,
                enable_rerank=False,
                max_rounds=1,
            )
            recalled = {m.rule_id for m in res.materials if m.citable and m.rule_id}
            exp_rules = gt.cited_rule_ids
            if not exp_rules or exp_rules[0] in recalled:
                primary_hits += 1
            if all(r in recalled for r in exp_rules):
                full_hits += 1
            # 专项统计需要多规则联合（含 must_include 例外/补差）的样本
            if len(exp_rules) >= 2:
                ex_total += 1
                if all(r in recalled for r in exp_rules):
                    ex_hits += 1

        elapsed_ms = round((time.perf_counter() - t_s) * 1000, 1)
        row = {
            "config": label,
            "primary_recall": f"{primary_hits}/100 ({primary_hits:.1f}%)",
            "full_recall": f"{full_hits}/100 ({full_hits:.1f}%)",
            "multi_rule_recall": f"{ex_hits}/{ex_total} ({(ex_hits/max(ex_total,1))*100:.1f}%)",
            "avg_ms": round(elapsed_ms / 100.0, 2),
        }
        ablation_rows.append(row)
        print(f"  [消融] {label}\n         主规则召回={row['primary_recall']} | 全规则召回={row['full_recall']} | 多条款联合={row['multi_rule_recall']} | 单均={row['avg_ms']}ms")

    # 3. 真实云端 BAAI/bge-reranker-v2-m3 阈值敏感性实验（24 题跨 8 类意图分层样本）
    picks = [
        "Q001", "Q004", "Q006", "Q017", "Q031", "Q032",   # 超时催送(含暴雨/空管/柜机纠偏/信息不足)
        "Q036", "Q038", "Q041",                            # 取消与退款
        "Q056", "Q059", "Q061",                            # 未收到餐
        "Q069", "Q071", "Q074",                            # 餐品洒漏
        "Q081", "Q083", "Q085",                            # 取餐柜异常(含冒烟安全)
        "Q087", "Q088", "Q090",                            # 赔付与费用争议(含 Q088 补差!)
        "Q094", "Q095",                                    # 重复投诉
        "Q098",                                            # 范围外
    ]
    sample_evs = [(q, ev) for q, ev in evidences if q.case_id in set(picks)]
    print(f"\n正在调用真实云端 {settings.rerank_model} 对 {len(sample_evs)} 题分层样本测重排分数与阈值敏感性...")

    # 拉取每题所有候选的真实 rerank_score（只调一次云端 rerank，再离线扫 0.20 / 0.35 / 0.50 三个阈值）
    raw_scored_cases: list[dict[str, Any]] = []
    rerank_latencies: list[float] = []
    for q, ev in sample_evs:
        t_r = time.perf_counter()
        # threshold=0.0 拿回完整分数分布
        res, dropped = await pipeline.retrieve(
            evidence=ev,
            use_remote_models=True,
            rerank_timeout_ms=4000,
            retrieval_timeout_sec=5.0,
            enable_rerank=True,
            rerank_min_score=0.0,
            max_rounds=1,
        )
        rerank_latencies.append((time.perf_counter() - t_r) * 1000)
        gt = gts[q.case_id]
        raw_scored_cases.append({
            "case_id": q.case_id,
            "intent": q.intent,
            "expected_rules": gt.cited_rule_ids,
            "degraded": res.degraded,
            "dropped_conflict_cases": dropped,
            "materials": [
                {
                    "chunk_id": m.chunk_id,
                    "rule_id": m.rule_id,
                    "citable": m.citable,
                    "source_channel": m.source_channel,
                    "rerank_score": m.rerank_score,
                }
                for m in res.materials
            ],
        })

    thresholds = [0.20, 0.35, 0.50]
    threshold_rows: list[dict[str, Any]] = []
    for th in thresholds:
        no_protect_primary = 0
        no_protect_full = 0
        with_protect_primary = 0
        with_protect_full = 0
        avg_aux_kept = 0.0
        killed_examples: list[str] = []

        for item in raw_scored_cases:
            exp = item["expected_rules"]
            mats = item["materials"]
            # 无保护：所有材料一律 >= th 才保留
            kept_no_prot = {m["rule_id"] for m in mats if m["citable"] and m["rerank_score"] >= th}
            # 有保护（生产态）：R1 / MUST_INCLUDE 豁免阈值淘汰
            kept_prot = {
                m["rule_id"]
                for m in mats
                if m["citable"] and (m["source_channel"] in ("R1_RULE_MATCH", "MUST_INCLUDE") or m["rerank_score"] >= th)
            }
            aux_kept = sum(1 for m in mats if not m["citable"] and m["rerank_score"] >= th)
            avg_aux_kept += aux_kept

            if not exp or exp[0] in kept_no_prot:
                no_protect_primary += 1
            if all(r in kept_no_prot for r in exp):
                no_protect_full += 1
            else:
                for r in exp:
                    if r not in kept_no_prot:
                        sc = next((m["rerank_score"] for m in mats if m["rule_id"] == r), -1)
                        killed_examples.append(f"{item['case_id']}:{r}({sc:.3f})")

            if not exp or exp[0] in kept_prot:
                with_protect_primary += 1
            if all(r in kept_prot for r in exp):
                with_protect_full += 1

        n_s = len(raw_scored_cases)
        trow = {
            "threshold": th,
            "no_protect_full_recall": f"{no_protect_full}/{n_s} ({no_protect_full/n_s*100:.1f}%)",
            "with_protect_full_recall": f"{with_protect_full}/{n_s} ({with_protect_full/n_s*100:.1f}%)",
            "avg_aux_noise_kept": round(avg_aux_kept / n_s, 2),
            "killed_without_protect": killed_examples[:6],
        }
        threshold_rows.append(trow)
        print(
            f"  [阈值 {th:.2f}] 无豁免保护全规则召回={trow['no_protect_full_recall']} | "
            f"有豁免保护全规则召回={trow['with_protect_full_recall']} | 平均保留辅助块={trow['avg_aux_noise_kept']} | "
            f"误杀样例={trow['killed_without_protect']}"
        )

    out_payload = {
        "embedding_mode": emb_mode,
        "rerank_model": settings.rerank_model,
        "rerank_avg_ms": round(sum(rerank_latencies) / max(len(rerank_latencies), 1), 1),
        "ablation_100": ablation_rows,
        "rerank_threshold_sensitivity_24": threshold_rows,
    }
    out_file = OUT_DIR / "e2_rag_ablation.json"
    out_file.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== E2 实验完成，原始结果已写入: {out_file} ===")


if __name__ == "__main__":
    asyncio.run(run_e2())

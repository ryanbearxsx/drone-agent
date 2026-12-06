"""
实验 E6（对应飞书 2.10 模块六 · 规模演进压测）：
构造 80 / 1,000 / 5,000 / 10,000 条 1024 维向量 Chunk，实测当前本地纯 Python 暴力余弦检索的：
- 单次检索 P50 / P95 延迟（ms）
- 全量向量常驻内存占用（MB）
- 量化出「超过多少条 Chunk 时本地扫描撞到 1.2s 检索红线、必须切 PostgreSQL + pgvector HNSW」的真实拐点！
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.retrieval.pipeline import cosine_similarity

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 2)


def main() -> None:
    print("=== 实验 E6：知识库规模外推压测（80 -> 10,000 条 1024 维 Chunk 延迟与内存拐点） ===")
    rng = random.Random(42)
    dim = 1024

    # 预先生成 10,000 条归一化 1024 维向量（模拟真实 BGE-M3 向量规模）
    print("正在构造 10,000 条 1024 维测试向量...")
    base_pool = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(1000)]
    full_vecs = [base_pool[i % 1000] for i in range(10000)]
    q_vec = [rng.uniform(-1.0, 1.0) for _ in range(dim)]

    scales = [80, 1000, 5000, 10000]
    rows = []
    for n in scales:
        subset = full_vecs[:n]
        # 估算内存中存储 n 条 1024 维 float 列表（Python float ~28B + list 指针 8B ≈ 36B/dim）与紧凑 float32（4B/dim）
        py_mem_mb = round((n * dim * 36) / (1024 * 1024), 2)
        f32_mem_mb = round((n * dim * 4) / (1024 * 1024), 2)

        trials = 15 if n <= 1000 else 5
        lats: list[float] = []
        for _ in range(trials):
            t0 = time.perf_counter()
            scored = [(i, cosine_similarity(q_vec, v)) for i, v in enumerate(subset)]
            scored.sort(key=lambda x: x[1], reverse=True)
            _ = scored[:10]
            lats.append((time.perf_counter() - t0) * 1000)

        p50 = pct(lats, 0.50)
        p95 = pct(lats, 0.95)
        within_budget = p95 < 200.0  # R3/R4 向量召回单步建议预算 <= 200ms（给整个 1.2s 检索留足重排空间）
        row = {
            "chunk_count": n,
            "vector_dim": dim,
            "python_scan_p50_ms": p50,
            "python_scan_p95_ms": p95,
            "python_list_mem_mb": py_mem_mb,
            "float32_pgvector_mem_mb": f32_mem_mb,
            "within_200ms_vector_budget": within_budget,
        }
        rows.append(row)
        flag = "OK (本地直扫即可)" if within_budget else "BOTTLENECK (需切 pgvector HNSW)"
        print(
            f"  [规模={n:5d} chunks] 纯Python余弦 P50={p50:7.1f}ms | P95={p95:7.1f}ms | "
            f"Python内存≈{py_mem_mb:6.1f}MB (float32≈{f32_mem_mb:5.1f}MB) | {flag}"
        )

    out_file = OUT_DIR / "e6_scale_extrapolation.json"
    out_file.write_text(json.dumps({"scales": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== E6 规模外推实验完成！结果已写入: {out_file} ===")


if __name__ == "__main__":
    main()
